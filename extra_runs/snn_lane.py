"""Train and score every spiking-network arm in plan.py, many networks at a time.

run.py starts this. By hand: python extra_runs/snn_lane.py --stages core
Finished networks are skipped, and an interrupted group continues from its last
saved epoch.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
import yaml

import snn_data
from configs import data_config
from plan import ARMS, PEOPLE, ROOT, STAGES, Arm
from snn_score import score, write
from stacked_snn import StackedSNN, _load_kernels, build_model, train

sys.path.insert(0, str(ROOT / "src"))

from sie.models.snn_model import apply_width_multiplier      # noqa: E402


def say(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def network_config(arm: Arm, units: dict, seed: int, epochs: int) -> dict:
    """What scripts/03 builds: the width multiplier, then input sizes from the encoders."""
    cfg = apply_width_multiplier(yaml.safe_load((ROOT / "configs/snn.yaml").read_text(encoding="utf-8")), arm.widths[0])
    cfg = copy.deepcopy(cfg)
    cfg["branches"] = {m: {**cfg["branches"][m], "input": n} for m, n in units.items()}
    cfg["train"].update(epochs=epochs, seed=seed, device="cuda" if torch.cuda.is_available() else "cpu")
    if arm.lr is not None:
        cfg["train"]["lr"] = arm.lr
    return cfg


def run_group(arm, jobs, people, tree, device, epochs):
    """Train ``jobs`` = [(person, seed)] together. All have the same layer sizes."""
    units = people[jobs[0][0]]["units"]
    ids = sorted({p for p, _ in jobs})
    sizes = {len(people[p]["train"]["y"]) for p in ids}, {len(people[p]["val"]["y"]) for p in ids}
    if any(len(s) != 1 for s in sizes):
        raise ValueError(f"people differ in the number of windows: {sizes}")
    n, n_val = (s.pop() for s in sizes)
    place = {p: i for i, p in enumerate(ids)}
    stack = lambda split: {m: torch.cat([people[p][split]["x"][m] for p in ids]).to(device) for m in units}  # noqa: E731
    data = {"x": stack("train"), "y": torch.cat([people[p]["train"]["y"] for p in ids]).to(device), "n": n,
            "first": [place[p] * n for p, _ in jobs],
            "val_x": stack("val"), "val_y": torch.cat([people[p]["val"]["y"] for p in ids]).to(device),
            "val_n": n_val, "val_first": [place[p] * n_val for p, _ in jobs]}
    configs = [network_config(arm, units, seed, epochs) for _, seed in jobs]
    net = StackedSNN([build_model(c, s) for c, (_, s) in zip(configs, jobs)],
                     people[ids[0]]["ticks"], people[ids[0]]["n_ticks"], device)
    name = "_".join(f"{p}-{s % 100}" for p, s in jobs)
    checkpoint = tree / "_stacked" / f"{abs(hash_text(name)):x}.pt"
    state = train(net, data, [s for _, s in jobs], configs[0]["train"], checkpoint=checkpoint, say=say)
    del data
    for p in ids:
        rows = [i for i, (q, _) in enumerate(jobs) if q == p]
        weights = [net.state_dict(i, state["best"]) for i in rows]
        for i, w, result in zip(rows, weights, score(weights, configs[rows[0]], people[p], device)):
            save(tree, jobs[i], configs[i], w, state, i, result, people[p], n_val)
    if checkpoint.exists():
        checkpoint.write_bytes(b"")                            # emptied, not deleted: the Drive copy is then emptied too
    return state["seconds"]


def hash_text(text):
    import zlib
    return zlib.crc32(text.encode())


def save(tree, job, cfg, weights, state, i, result, person, n_val):
    """The files scripts/03 writes, then the scores."""
    out = tree / f"s{job[0]}" / f"snn_s{job[1]}"
    (out / "models").mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": weights, "config": cfg, "branch_inputs": person["units"]}, out / "models" / "snn.pt")
    curve = state["history"][i]
    (out / "snn_training.json").write_text(json.dumps({
        "n_parameters": sum(v.numel() for v in weights.values()), "best_val_r2": state["score"][i],
        "test": result["test"], "split_protocol": person["protocols"]["train"],
        "n_windows": {k: len(person[k]["y"]) for k in ("train", "val", "strict", "calibrated")},
        "duty_cycle": person["duty"], "trained_by": "extra_runs/stacked_snn.py",
        "torch": torch.__version__, "device": cfg["train"]["device"], "epochs_run": len(curve),
        "best_epoch": max(range(len(curve)), key=lambda e: curve[e][1]),
        "epoch_limit": cfg["train"]["epochs"], "curve_loss_valr2": curve}, indent=1), encoding="utf-8")
    write(result, tree, *job)


def group_size(arm, device):
    """How many networks fit. Measured peak for 36 sEMG networks: 3.4 GB at x1.0, 1.8 at x0.5."""
    if device == "cpu":
        return 12
    free = torch.cuda.mem_get_info()[0] / 1e9
    data = 3.0 if arm.data != "emg" or arm.windows > 8000 else 1.0
    each = 0.12 * max(arm.widths[0], 0.15) * (1.5 if arm.data != "emg" else 1.0)
    return int(max(3, min(36, (free - data - 1.5) / each)))


def load_people(data, need, a, windows=8000, transfer=False, small=None):
    """Spike files for ``need``, built if missing. ``small`` shrinks them for the smoke test."""
    tag = f"{data}_{windows}{'_transfer' if transfer else ''}{'_smoke' if a.smoke else ''}"
    files = {p: a.work / f"{tag}_s{p}.pt" for p in need}
    args = [(p, str(data_config(data, p, a.extra, multi=transfer)), str(files[p])) for p in need if not files[p].exists()]
    kw = {"cache": str(a.cache), "transfer": transfer, "windows": windows, **(small or {})}
    if args:
        with ProcessPoolExecutor(1 if transfer else max(1, min(a.jobs, len(args))),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            for done in [pool.submit(snn_data.build, *x, **kw) for x in args]:
                say("    data " + done.result())
    return {p: torch.load(files[p], weights_only=False) for p in need}


def rescore_originals(a, device, small):
    """Score the study's own spiking networks again: their error in glove units, and a check.

    The stored accuracy and energy came from the original code on a CPU. If this
    scorer gives anything else, the new numbers cannot be put next to the old.
    """
    uni = a.extra.parent
    people = PEOPLE[-1:] if a.smoke else PEOPLE
    check = a.extra / "r0/rescore_check.json"
    rows = json.loads(check.read_text(encoding="utf-8")) if check.exists() else {}
    for sensors, trees in (("emg", [uni / "emg_only"]), ("all", [uni, *sorted((uni / "capacity").glob("snn_w*"))])):
        for p in people:
            out = a.extra / f"r0/s{p}.{sensors}.json"
            known = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
            data = None
            for tree in trees:
                files = [f for f in sorted(tree.glob(f"s{p}/snn_s*/models/snn.pt"))
                         if f.relative_to(uni).as_posix() not in known]
                if not files:
                    continue
                data = data or load_people(sensors, [p], a, small=small)[p]
                saved = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
                for f, result in zip(files, score([x["state_dict"] for x in saved], saved[0]["config"], data, device)):
                    key, seed = f.relative_to(uni).as_posix(), f.parts[-3].split("_s")[1]
                    known[key] = {k: {"joints": v, "doa": None} for k, v in result["glove"].items()}
                    row = rows[key] = {"now": {k: v["snn"]["median_per_dof"] for k, v in result["protocols"].items()},
                                       "energy_now": result["energy"]["energy_pj_per_prediction_45nm"]}
                    old = tree / f"protocol_s{p}.seed{seed}.io.json"
                    if old.exists():
                        stored = json.loads(old.read_text(encoding="utf-8"))["protocols"]
                        row["stored"] = {k: v["snn"].get("median_per_dof") for k, v in stored.items() if v.get("snn")}
                    old = tree / f"energy_s{p}.seed{seed}.json"
                    if old.exists():
                        row["energy_stored"] = json.loads(old.read_text(encoding="utf-8"))["snn"]["energy_pj_per_prediction_45nm"]
            if data is not None:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(known, indent=2), encoding="utf-8")
                check.write_text(json.dumps(rows, indent=1), encoding="utf-8")
                say(f"    original spiking networks of S{p} ({sensors}) scored again")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--extra", type=Path, default=ROOT / "results/uni/extra")
    ap.add_argument("--cache", type=Path, default=ROOT / "data/interim")
    ap.add_argument("--work", type=Path, default=ROOT / "data/processed/extra", help="spike files, rebuilt if missing")
    ap.add_argument("--stages", nargs="+", default=list(STAGES))
    ap.add_argument("--arms", nargs="+", help="only these folders from plan.py, e.g. check_snn_all_w0.25")
    ap.add_argument("--jobs", type=int, default=2, help="processes for building the data")
    ap.add_argument("--smoke", action="store_true", help="one person, one seed, two epochs, few windows")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    small = dict(windows=256, val_windows=64, test_windows=128) if a.smoke else {}
    say(f"spiking networks on {device}, compiled neuron loop: {'yes' if _load_kernels() else 'no (about 20 times slower, same results)'}")
    failed, loaded, people = 0, None, {}
    for arm in sorted((x for x in ARMS if x.net == "snn" and x.stage in a.stages
                       and (not a.arms or x.tree in a.arms)), key=lambda x: STAGES.index(x.stage)):
        tree = a.extra / arm.tree
        ids, seeds = (arm.people[-1:], arm.seeds[:1]) if a.smoke else (arm.people, arm.seeds)
        todo = [(p, s) for s in seeds for p in ids if not (tree / f"energy_s{p}.seed{s}.json").exists()]
        if not todo:
            continue
        say(f"[{arm.tree}] {len(todo)} network(s) to train")
        try:
            key, need = (arm.data, arm.windows, arm.transfer), sorted({p for p, _ in todo})
            if key != loaded:
                people, loaded = {}, key
                gc.collect()
            people.update(load_people(arm.data, [p for p in need if p not in people], a, arm.windows, arm.transfer, small))
            size, groups = group_size(arm, device), {}
            for job in todo:
                groups.setdefault(tuple(sorted(people[job[0]]["units"].items())), []).append(job)
            for jobs in groups.values():
                while jobs:
                    batch = jobs[:size]
                    try:
                        seconds = run_group(arm, batch, people, tree, device, 2 if a.smoke else arm.epochs)
                    except torch.cuda.OutOfMemoryError:        # the CNN processes share this GPU
                        if len(batch) == 1:
                            raise
                        size = max(1, len(batch) // 2)
                        say(f"[{arm.tree}] out of GPU memory; trying {size} networks at a time")
                        gc.collect()
                        torch.cuda.empty_cache()
                        continue
                    jobs = jobs[size:]
                    say(f"[{arm.tree}] {len(batch)} network(s) trained and scored, {seconds / 60:.1f} min of training")
        except Exception as err:                              # noqa: BLE001 -- keep going with the next arm
            import traceback
            traceback.print_exc()
            say(f"[{arm.tree}] FAILED: {err}")
            failed += 1
        torch.cuda.empty_cache()
    if "error" in a.stages and not a.arms:
        people = {}
        try:
            rescore_originals(a, device, small)
        except Exception:                                      # noqa: BLE001
            import traceback
            traceback.print_exc()
            failed += 1
    say(f"spiking networks finished, {failed} arm(s) failed")
    return 1 if failed else 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    raise SystemExit(main())
