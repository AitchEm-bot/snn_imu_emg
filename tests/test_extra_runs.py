"""The fast code in extra_runs/ against the original code it stands in for.

The extra runs are only worth anything if a network trained in a stack is the
network scripts/03 would have trained, and a CNN trained from cached tensors is
the one scripts/04 would have. These use made-up data and run on a CPU.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "extra_runs"), str(ROOT / "src")]

import batched                                              # noqa: E402
import plan                                                 # noqa: E402
import stacked_snn                                          # noqa: E402
from sie import pipeline                                    # noqa: E402
from sie.encoding.clock import MultiRateClock               # noqa: E402
from sie.encoding.delta import DeltaEncoder                 # noqa: E402
from sie.encoding.rate import PopulationRateEncoder         # noqa: E402
from sie.metrics.regression import regression_report        # noqa: E402
from sie.models.snn_model import MultiRateSNN, apply_width_multiplier  # noqa: E402
from sie.train.loops import build_optimiser                 # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
T = 40
TICKS = {"emg": np.arange(T), "acc": np.arange(0, T, 7), "mag": np.arange(3, T, 13)}


def _config(width=0.06, dropout=0.0):
    cfg = apply_width_multiplier(yaml.safe_load((ROOT / "configs/snn.yaml").read_text(encoding="utf-8")), width)
    cfg = copy.deepcopy(cfg)
    cfg["branches"] = {m: {**cfg["branches"][m], "input": 12, "dropout": dropout} for m in TICKS}
    cfg["fusion"]["dropout"] = dropout
    return cfg


def _spikes(n, seed=0):
    rng = np.random.default_rng(seed)
    return {m: torch.from_numpy((rng.random((n, len(t), 12)) < 0.35).astype(np.uint8)) for m, t in TICKS.items()}


def _network(cfg, seed):
    """Starting weights scaled up: on these few input units the deeper layers would never fire."""
    model = stacked_snn.build_model(cfg, seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "readout" not in name:
                p.mul_(5)
    return model


def _original_input(x):
    """[window, arriving tick, unit] -> the original [window, unit, tick] with silence filled in."""
    full = {}
    for m, s in x.items():
        full[m] = torch.zeros(len(s), 12, T)
        full[m][:, :, TICKS[m]] = s.permute(0, 2, 1).float()
    return full


MASKS = {m: torch.tensor(np.isin(np.arange(T), t)) for m, t in TICKS.items()}


@pytest.mark.parametrize("device", DEVICES)
def test_stacked_forward_and_spike_counts_match_the_original(device):
    cfg, x = _config(0.25), _spikes(9)
    models = [_network(cfg, s).eval() for s in (1, 2, 3)]
    net = stacked_snn.StackedSNN(models, TICKS, T, device)
    pred, counts = stacked_snn.predict(net, x, count=True, batch=4)
    for i, model in enumerate(models):
        with torch.no_grad():
            want = model(_original_input(x), MASKS)
        np.testing.assert_allclose(pred[i], want.numpy(), atol=2e-5)
        for layer, _, name in model.synops_pairs():
            assert counts[name][i] == layer.n_spikes, name
            assert layer.n_spikes > 0, f"{name} never fired: this would prove nothing"


@pytest.mark.parametrize("device", DEVICES)
def test_stacked_training_matches_the_original_step_by_step(device):
    """Same windows, no dropout: loss, clipping, weight decay, Adam and schedule must all agree."""
    cfg, n, batch = _config(), 32, 8
    cfg["train"].update(epochs=3, batch_size=batch)
    seeds, x, val = [11, 12], _spikes(2 * n, 1), _spikes(10, 2)
    y, val_y = torch.randn(2 * n, 18) * 3, torch.randn(10, 18)
    originals = [_network(cfg, s) for s in seeds]
    net = stacked_snn.StackedSNN(originals, TICKS, T, device)
    data = {"x": {m: v.to(device) for m, v in x.items()}, "y": y.to(device), "n": n, "first": [0, n],
            "val_x": {m: v.to(device) for m, v in val.items()}, "val_y": val_y.to(device), "val_n": 10, "val_first": [0, 0]}
    state = stacked_snn.train(net, data, seeds, cfg["train"], say=lambda text: None)
    for i, (seed, model) in enumerate(zip(seeds, originals)):
        opt = build_optimiser(model, cfg)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=3)
        for epoch in range(3):
            order = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 1000 + epoch)) + i * n
            losses = []
            for rows in order.split(batch):
                opt.zero_grad()
                loss = torch.nn.functional.mse_loss(
                    model(_original_input({m: v[rows] for m, v in x.items()}), MASKS), y[rows])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
                opt.step()
                losses.append(loss.item())
            sched.step()
            with torch.no_grad():
                r2 = regression_report(val_y.numpy(), model(_original_input(val), MASKS).numpy())["mean_r2_active_dofs"]
            assert state["history"][i][epoch] == pytest.approx((np.mean(losses), r2), abs=2e-3)
        assert model.fusion.spiking_layers[0].n_spikes > 0, "no spikes reached the readout: this would prove nothing"
        for k, v in model.state_dict().items():
            np.testing.assert_allclose(state["p"][k][i].cpu().numpy(), v.numpy(), atol=2e-3, err_msg=k)


def test_an_interrupted_stack_resumes_to_the_same_weights(tmp_path):
    cfg, x, val = _config(dropout=0.1), _spikes(24, 3), _spikes(8, 4)
    cfg["train"].update(epochs=6, batch_size=8, early_stopping_patience=2)
    data = {"x": x, "y": torch.randn(24, 18), "n": 24, "first": [0, 0], "val_x": val,
            "val_y": torch.randn(8, 18), "val_n": 8, "val_first": [0, 0]}

    def run(**kw):
        net = stacked_snn.StackedSNN([stacked_snn.build_model(cfg, s) for s in (5, 6)], TICKS, T, "cpu")
        return stacked_snn.train(net, data, [5, 6], cfg["train"], say=lambda text: None, **kw)

    whole = run()
    run(checkpoint=tmp_path / "c.pt", stop_after=2)
    resumed = run(checkpoint=tmp_path / "c.pt")
    assert resumed["history"] == whole["history"]
    for k, v in whole["best"].items():
        assert torch.equal(v, resumed["best"][k]), k


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs a GPU")
def test_the_compiled_neuron_loop_is_used_and_agrees_with_plain_pytorch(monkeypatch):
    x = torch.randn(3, 222, 8, 16, device="cuda") * 0.4
    grads = []
    for plain in (False, True):
        if plain:
            monkeypatch.setattr(stacked_snn, "_load_kernels", dict)
        elif not stacked_snn._load_kernels():
            pytest.skip("this PyTorch cannot compile the loop; the plain version is used")
        current = x.clone().requires_grad_()
        spikes = stacked_snn.LIF.apply(current)
        (spikes * x.cos()).sum().backward()
        grads.append((spikes.detach(), current.grad))
    assert torch.equal(grads[0][0], grads[1][0])
    torch.testing.assert_close(grads[0][1], grads[1][1], atol=1e-3, rtol=1e-3)


class _Window:
    def __init__(self, rng):
        self.inputs = {m: rng.normal(size=(int(0.2 * r), c)).cumsum(0).astype(np.float32)
                       for m, r, c in (("emg", 1111, 4), ("acc", 148, 6), ("mag", 74, 6))}
        self.target, self.label = rng.normal(size=18), 0


def test_batched_encoding_and_resampling_match_one_window_at_a_time():
    rng = np.random.default_rng(0)
    windows, rates = [_Window(rng) for _ in range(7)], {"emg": 1111, "acc": 148, "mag": 74}
    joined = {m: np.concatenate([w.inputs[m] for w in windows]) for m in rates}
    encoders = {"emg": DeltaEncoder(4, 1111).fit(joined["emg"]),
                "acc": PopulationRateEncoder(6, 148, n_fields=4).fit(joined["acc"]),
                "mag": PopulationRateEncoder(6, 74, n_fields=4).fit(joined["mag"])}
    clock = MultiRateClock(rates, base_rate_hz=1111)
    grid = clock.build_grid(0.2)
    spikes, ticks = batched.spikes(windows, encoders, grid, chunk=3)
    cnn = batched.common_rate(windows, clock, 1111, chunk=3)
    one_spikes = pipeline.TickGridDataset(windows, encoders, clock, grid)
    one_cnn = pipeline.CommonRateDataset(windows, clock, 1111)
    for i in range(len(windows)):
        for m, want in one_spikes[i][0].items():
            full = np.zeros((grid.n_ticks, want.shape[0]), np.float32)
            full[ticks[m]] = spikes[m][i]
            np.testing.assert_array_equal(full.T, want.numpy())
        np.testing.assert_allclose(cnn[i], one_cnn[i][0].numpy(), atol=1e-6)


def test_cached_loader_draws_the_same_batches_as_the_original(monkeypatch):
    import cnn_worker
    rng = np.random.default_rng(1)
    clock = MultiRateClock({"emg": 1111, "acc": 148, "mag": 74}, base_rate_hz=1111)
    prepared = {"splits": {"train": [_Window(rng) for _ in range(20)], "val": [_Window(rng) for _ in range(5)],
                           "test": [_Window(rng) for _ in range(5)], "calibration": []}, "clock": clock}
    for name in ("load_recordings", "_prepare_from", "make_loaders"):
        monkeypatch.setattr(pipeline, name, getattr(pipeline, name))
    monkeypatch.setattr(cnn_worker, "DEVICE", "cpu")
    original = pipeline.make_loaders
    cnn_worker.install_caches()
    drawn = []
    for make in (original, pipeline.make_loaders):
        torch.manual_seed(3)
        loader = make(dict(prepared), batch_size=8, mode="cnn")
        drawn.append([(x, y) for _ in range(2) for x, y, _ in loader["train"]] + [torch.rand(1)])
    assert len(drawn[0]) == len(drawn[1]) == 5
    assert torch.equal(drawn[0][-1], drawn[1][-1]), "the two loaders use up random numbers differently"
    for (x, y), (x2, y2) in zip(drawn[0][:-1], drawn[1][:-1]):
        torch.testing.assert_close(x, x2)
        assert torch.equal(y, y2)


def _made_up_results(uni, people, lead):
    """Every run in plan.ARMS, with the CNN ahead by ``lead`` and accuracy rising with width."""
    _made_up_results_for(plan.ARMS, uni, people, lead)


def _made_up_results_for(arms, uni, people, lead=0.0):
    import json
    channels = {"emg": 16, "all": 160}
    for a in arms:
        for p in people:
            for s in a.seeds:
                tree = uni / "extra" / a.tree
                folder = tree / f"s{p}" / f"{a.net}_s{s}"
                folder.mkdir(parents=True)
                score = {w: 0.5 + 0.01 * p + 0.1 * w + (lead if a.net == "cnn" else 0) for w in a.widths}
                entry = {w: {"median_per_dof": v, "mean_active": v} for w, v in score.items()}
                proto = {k: {"cnn": {f"{w:g}": e for w, e in entry.items()} if a.net == "cnn" else {},
                             "snn": entry[a.widths[0]] if a.net == "snn" else {}} for k in ("strict", "calibrated")}
                curve = [[1.0, 0.1], [0.5, 0.3], [0.4, 0.2]]
                trained = {f"{w:g}": {"input_channels": channels[a.data], "input_samples": 222, "curve_loss_valr2": curve}
                           for w in a.widths} if a.net == "cnn" else {"curve_loss_valr2": curve}
                (folder / f"{a.net}_training.json").write_text(json.dumps(trained))
                (tree / f"protocol_s{p}.seed{s}.io.json").write_text(json.dumps({"protocols": proto}))
                if a.net == "snn":
                    (tree / f"energy_s{p}.seed{s}.json").write_text(json.dumps({"snn": {
                        "energy_pj_per_prediction_45nm": 1e5, "neuron_updates_per_prediction": 1000, "spikes_per_prediction": 9}}))


def test_report_recovers_a_known_difference(tmp_path, monkeypatch):
    import report
    arms = [plan.Arm("core", "r1_emg", "cnn", "emg", (0.06, 0.25), seeds=plan.ONE),
            plan.Arm("core", "r2_snn_w0.06", "snn", "emg", (0.06,), seeds=plan.ONE),
            plan.Arm("core", "r2_snn_w0.25", "snn", "emg", (0.25,), seeds=plan.ONE)]
    for module in (plan, report):
        monkeypatch.setattr(module, "ARMS", arms)
    _made_up_results(tmp_path, plan.PEOPLE, lead=0.05)
    monkeypatch.setattr(sys, "argv", ["report.py", "--extra", str(tmp_path / "extra")])
    assert report.main() == 0
    import csv
    out = tmp_path / "extra/report"
    with (out / "tests.csv").open(encoding="utf-8") as fh:
        rows = {(r["family"], r["comparison"], r["cohort"]): r for r in csv.DictReader(fh)}
    main = rows["A. Best spiking network against best CNN, calibrated, 60 epochs", "sEMG: CNN - SNN", "all"]
    assert float(main["mean"]) == pytest.approx(0.05) and int(main["n"]) == 10 and int(main["positive"]) == 10
    assert float(main["p"]) == pytest.approx(2 / 2 ** 10)
    with (out / "matching.csv").open(encoding="utf-8") as fh:
        match = next(r for r in csv.DictReader(fh) if r["who"] == "able-bodied mean" and r["snn_width"] == "0.25")
    # SNN x0.25 scores 0.02 above CNN x0.06 minus its 0.05 lead: the small CNN is accurate enough.
    assert match["cnn_width"] == "0.06"
    full = 100 + 1000 * 8.3e-3 + 18 * 222 * 4.6e-3
    assert float(match["ratio_full"]) == pytest.approx(285.706 / full, rel=1e-3)
    assert (out / "frontier.png").stat().st_size > 10_000


def test_report_finds_every_cnn_width_under_the_name_the_scripts_give_it(tmp_path, monkeypatch):
    """scripts/04 writes x1.0 as "1". The first report looked for "1.0" and left that width out."""
    import json
    import report
    arms = [plan.Arm("core", "r1_emg_more", "cnn", "emg", report.CNN_WIDTHS, seeds=plan.ONE)]
    monkeypatch.setattr(report, "ARMS", arms)
    _made_up_results_for(arms, tmp_path, plan.PEOPLE[:1])
    (tmp_path / "extra/r0").mkdir()
    (tmp_path / "extra/r0/s1.emg.json").write_text(json.dumps({
        f"extra/r1_emg_more/s1/cnn_s{plan.ONE[0]}/models/cnn_x{w:g}.pt": {k: {"joints": {"mae": w}} for k in report.PROTOCOLS}
        for w in report.CNN_WIDTHS}))
    runs = report.load_runs(tmp_path / "extra")
    assert [r["width"] for r in runs] == [str(w) for w in report.CNN_WIDTHS]
    for r in runs:
        assert r["calibrated"] and r["strict"] and r["full"] and r["best_epoch"], r["width"]
        assert r["calibrated_mae"] == float(r["width"])
    assert 'f"{width:g}"] = {' in (ROOT / "scripts/04_train_cnn.py").read_text(encoding="utf-8")


def test_width_is_never_chosen_on_the_person_being_scored():
    import report

    class Two:
        table = {"a": {p: 0.5 for p in plan.PEOPLE}, "b": {p: 0.4 for p in plan.PEOPLE} | {1: 0.9}}

        def get(self, name, k):
            return self.table[name]
    scores, chosen = report.best_width(Two(), {0.1: "a", 0.2: "b"}, "calibrated", 60)
    assert chosen[1] == 0.1 and scores[1] == 0.5, "S1's own high score at 0.2 must not pick the width for S1"


def test_only_a_recent_unfinished_session_blocks_the_folder(tmp_path):
    from datetime import datetime, timezone
    from session_check import live_session
    log, now = tmp_path / "sync_log.txt", datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc)
    assert live_session(log, now) is None
    for line, blocked in (("2026-12-31T11:50:00Z  periodic", True), ("2026-12-31T11:50:00Z  final", False),
                          ("2026-12-31T11:20:00Z  periodic", False)):
        log.write_text("2026-12-31T09:00:00Z  periodic\n" + line + "\n")
        assert bool(live_session(log, now)) is blocked, line


def test_the_notebook_calls_files_and_stages_that_exist():
    import json
    import re
    cells = json.loads((ROOT / "notebooks/extra_runs_full.ipynb").read_text(encoding="utf-8"))["cells"]
    text = "\n".join("".join(c["source"]) for c in cells)
    for path in set(re.findall(r"(?:extra_runs|scripts|notebooks)/[\w./]+\.(?:py|sh|md|ipynb)", text)):
        assert (ROOT / path).exists(), path
    assert all(not c.get("outputs") for c in cells)
    assert "SIE_RUNNER" in (ROOT / "scripts/run_colab.sh").read_text(encoding="utf-8")


def test_plan_is_consistent():
    trees = [a.tree for a in plan.ARMS]
    assert len(trees) == len(set(trees)), "two arms would write to the same folder"
    assert all(a.stage in plan.STAGES and a.net in ("cnn", "snn") for a in plan.ARMS)
    assert all(len(a.widths) == 1 for a in plan.ARMS if a.net == "snn")
    counts = {n: sum(plan.n_models(a) for a in plan.ARMS if a.net == n) for n in ("cnn", "snn")}
    readme = (ROOT / "extra_runs/README.md").read_text(encoding="utf-8")
    for n in counts.values():
        assert f"{n:,}" in readme, "extra_runs/README.md gives a different number of runs"
