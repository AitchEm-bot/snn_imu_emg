"""Export a trained MultiRateSNN into a Lava process graph.

THE ONLY PART OF THIS PROJECT THAT NEEDS PYTHON 3.10. lava-nc and lava-dl both
pin ``>=3.10,<3.11``. Training runs on plain PyTorch with the same CUBA dynamics
(models/neurons.py), so everything else -- windowing, encoding, training, energy
accounting, the CNN comparison -- works on any modern interpreter. Only the
hardware-faithful simulation needs the pinned environment.

That split is deliberate. Making lava a hard dependency of the whole pipeline
would mean a single unavailable interpreter blocks every result, including the
ones that do not involve Loihi at all.

WHAT THE EXPORT IS FOR. The PyTorch model and the Lava graph must agree: if they
do not, either the training dynamics or the simulation is wrong, and the energy
numbers describe a network nobody trained. ``verify_equivalence`` checks the spike
trains match rather than assuming they do.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

PYTHON_REQUIREMENT = ">=3.10,<3.11"


class LavaUnavailable(RuntimeError):
    """lava-nc / lava-dl are not importable in this interpreter."""


def lava_available() -> bool:
    try:
        import lava.magma.core.run_configs  # noqa: F401
        return True
    except Exception:
        return False


def require_lava() -> None:
    if not lava_available():
        import sys
        raise LavaUnavailable(
            f"lava-nc requires Python {PYTHON_REQUIREMENT}; this interpreter is "
            f"{sys.version_info.major}.{sys.version_info.minor}. "
            "Install Python 3.10 (`winget install Python.Python.3.10`), create a "
            "venv with it, and `pip install lava-nc lava-dl`. Training and the "
            "energy model do NOT need this -- only the Loihi simulation does."
        )


def export_snn(model, path) -> Path:
    """Write weights and neuron parameters in a Lava-loadable form.

    Deliberately a plain .npz plus a JSON manifest rather than a pickled Lava
    graph: the artefact has to be readable by an interpreter that does not have
    lava installed, which is the one doing the training.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    weights: dict[str, np.ndarray] = {}
    manifest: dict = {"neuron": {}, "branches": {}, "fusion": {}, "readout": {}}
    neuron_cfg = model.cfg.get("neuron", {})
    manifest["neuron"] = {
        "model": "cuba",
        "threshold": float(neuron_cfg.get("threshold", 1.25)),
        "current_decay": float(neuron_cfg.get("current_decay", 0.25)),
        "voltage_decay": float(neuron_cfg.get("voltage_decay", 0.03)),
    }

    for name in model.branch_names:
        branch = model.branches[name]
        manifest["branches"][name] = {
            "n_inputs": branch.n_inputs,
            "widths": [int(l.out_features) for l in branch.weight_layers],
        }
        for i, layer in enumerate(branch.weight_layers):
            weights[f"branch.{name}.W{i}"] = layer.weight.detach().cpu().numpy()

    manifest["fusion"] = {
        "mode": model.fusion.mode,
        "widths": [int(l.out_features) for l in model.fusion.weight_layers],
    }
    for i, layer in enumerate(model.fusion.weight_layers):
        weights[f"fusion.W{i}"] = layer.weight.detach().cpu().numpy()

    manifest["readout"] = {
        "type": "leaky_integrator" if getattr(model, "regression", True) else "classification",
        "n_outputs": int(model.readout.weights.out_features),
        "voltage_decay": float(getattr(model.readout, "voltage_decay", 0.05)),
        "average_last": int(getattr(model.readout, "average_last", 8)),
    }
    # The Lava graph has to reproduce the readout's view of the window, and the
    # warm-up discard happens in snn_model.forward rather than in the readout,
    # so it is not recoverable from the readout module alone.
    manifest["integration"] = {"warmup_ticks": int(getattr(model, "warmup_ticks", 0))}
    manifest["fusion"]["branch_order"] = sorted(model.branch_names)
    manifest["fusion"]["branch_widths"] = {
        n: int(model.branches[n].n_outputs) for n in sorted(model.branch_names)}
    weights["readout.W"] = model.readout.weights.weight.detach().cpu().numpy()
    if model.readout.weights.bias is not None:
        weights["readout.b"] = model.readout.weights.bias.detach().cpu().numpy()

    np.savez_compressed(path.with_suffix(".npz"), **weights)
    path.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("exported %d weight tensors -> %s", len(weights), path.with_suffix(".npz").name)
    return path.with_suffix(".npz")


def quantise_weights(weights: np.ndarray, bits: int = 8) -> tuple[np.ndarray, float]:
    """Symmetric per-tensor quantisation to Loihi's fixed-point weights.

    Loihi stores weights at 8-bit precision. Reporting energy from a float32
    simulation and accuracy from a float32 model, while claiming a hardware result,
    quietly assumes quantisation is free. It is not, and the quantised accuracy is
    what ``configs/snn.yaml -> lava.precision: fixed`` asks for.
    """
    scale = float(np.abs(weights).max())
    if scale < 1e-12:
        return np.zeros_like(weights, dtype=np.int8), 1.0
    levels = 2 ** (bits - 1) - 1
    quantised = np.clip(np.round(weights / scale * levels), -levels, levels)
    return quantised.astype(np.int8), scale / levels


def lava_fixed_weights(weights: np.ndarray, bits: int = 8) -> tuple[np.ndarray, float]:
    """Quantise to the integer weights Loihi actually stores, and return the step.

    Returns ``(w_int, step)`` such that ``weights ~= w_int * step``.

    THE FACTOR OF TWO IS NOT COSMETIC. Lava's fixed-point Dense pushes weights
    through ``clip_weights(w, MIXED, num_bits=8)`` -> [-256, 255] and then
    ``truncate_weights(w, MIXED, 8)``, which for mixed-sign weights computes
    ``(w >> 1) << 1`` -- it ZEROES THE LEAST SIGNIFICANT BIT, because a
    mixed-sign Loihi synapse spends one of its eight bits on the sign. Handing
    it a plain int8 would therefore silently throw away a bit of precision and
    charge the loss to "quantisation error". Quantising to +/-127 and storing
    ``2 * q`` keeps every value even, so the truncation is a no-op and the
    exported weights survive Lava's pipeline unchanged.

    Each layer gets its own step. That is sound because the layer inputs are
    binary spikes: nothing is carried across a layer boundary except events, so
    the scales do not have to compose. The threshold is what absorbs the step
    (``vth = threshold / step``), which is why it is derived here.
    """
    scale = float(np.abs(weights).max())
    levels = 2 ** (bits - 1) - 1          # 127
    if scale < 1e-12:
        return np.zeros(weights.shape, dtype=np.int32), 1.0
    step = scale / levels
    q = np.clip(np.round(weights / step), -levels, levels)
    return (q.astype(np.int32) * 2), (step / 2.0)


def _fixed_threshold(threshold: float, step: float) -> int:
    """Loihi's 17-bit unsigned vth, in units of one weight step."""
    vth = int(round(float(threshold) / step))
    if vth < 1:
        raise ValueError(
            f"threshold {threshold} quantises to vth={vth}; the layer would fire "
            "on every tick. The weight scale is wrong, not the network."
        )
    if vth > 131071:
        raise ValueError(
            f"vth={vth} exceeds Loihi's 17-bit threshold register (131071). "
            "The weight step is too small for this threshold."
        )
    return vth


def build_lava_network(manifest_path, *, arrival_masks, n_windows, window_ticks,
                       spike_inputs=None):
    """Construct the whole Lava process graph: inputs -> branches -> fusion -> readout.

    Parameters
    ----------
    manifest_path : path
        Prefix written by :func:`export_snn` (``.json`` manifest + ``.npz`` weights).
    arrival_masks : dict[str, array of bool], each length ``window_ticks``
        Which ticks each modality actually delivered a sample on, from the
        phase-accumulator clock grid. This is what gates the branches.
    n_windows, window_ticks : int
        Windows are run back to back through ONE graph -- building a 27-process
        graph per window would cost far more than the simulation. Each layer
        resets its state on its own window boundary.
    spike_inputs : dict[str, array] ``[n_units, n_windows * window_ticks]``, optional
        Encoder output, already merged onto the tick grid. Omitted -> zeros,
        which builds the topology without driving it.

    Returns
    -------
    (processes, manifest, meta)
        ``meta`` carries what the caller cannot recover from the graph: the
        weight step per layer, the pipeline depth, and the total number of
        timesteps to run (``n_windows * window_ticks + max pipeline depth``, so
        the last window's spikes reach the readout instead of being truncated).
    """
    require_lava()
    from lava.proc.dense.process import Dense
    from lava.proc.io.source import RingBuffer

    from .lava_procs import GatedCubaLIF, LeakyReadout

    manifest = json.loads(Path(manifest_path).with_suffix(".json").read_text())
    weights = np.load(Path(manifest_path).with_suffix(".npz"))
    neuron = manifest["neuron"]

    n_ticks_total = int(n_windows) * int(window_ticks)

    # Loihi's decay registers are 12-bit fractions. ds_offset = 1 is added to du
    # inside the model (AbstractPyLifModelFixed.__init__), dm_offset = 0 is not,
    # so the two conversions are not the same expression.
    du = int(round(neuron["current_decay"] * 4096)) - 1
    dv = int(round(neuron["voltage_decay"] * 4096))
    du = int(np.clip(du, 0, 4095))
    dv = int(np.clip(dv, 0, 4095))

    branch_order = manifest["fusion"].get("branch_order") or sorted(manifest["branches"])
    warmup = int(manifest.get("integration", {}).get("warmup_ticks", 0))
    average_last = int(manifest["readout"].get("average_last", 8))

    processes: dict[str, object] = {}
    meta: dict = {
        "weight_step": {},
        "vth": {},
        "du": du, "dv": dv,
        "depth": {},
        "window_ticks": int(window_ticks),
        "n_windows": int(n_windows),
        "effective_decays": {
            "current": (4096 - (du + 1)) / 4096.0,
            "voltage": (4096 - dv) / 4096.0,
        },
    }

    # ---------------------------------------------------------------- inputs
    # One spike source per modality. The encoders already produced these at the
    # modality's native rate and clock.merge placed them on the shared tick
    # grid, all-zero on ticks the modality did not deliver -- so a source row is
    # silent, not interpolated, which is what the branch gate then acts on.
    branch_last = {}
    for name in branch_order:
        spec = manifest["branches"][name]
        n_inputs = int(spec["n_inputs"])
        if spike_inputs is not None:
            data = np.asarray(spike_inputs[name])
            if data.shape != (n_inputs, n_ticks_total):
                raise ValueError(
                    f"spike_inputs[{name!r}] is {data.shape}, expected "
                    f"{(n_inputs, n_ticks_total)}"
                )
        else:
            data = np.zeros((n_inputs, n_ticks_total))
        # Pad so the ring buffer cannot wrap during the pipeline flush and
        # re-inject window 0 at the end of the run.
        pad = np.zeros((n_inputs, len(branch_order) + 4), dtype=np.int32)
        source = RingBuffer(data=np.concatenate(
            [data.astype(np.int32), pad], axis=1))
        processes[f"input.{name}"] = source

        mask = np.asarray(arrival_masks[name], dtype=bool).reshape(-1)
        if mask.size != window_ticks:
            raise ValueError(
                f"arrival_masks[{name!r}] has {mask.size} ticks, expected {window_ticks}")
        gate = np.tile(mask, int(n_windows))

        previous_out = source.s_out
        n_in = n_inputs
        for i, width in enumerate(spec["widths"]):
            w_int, step = lava_fixed_weights(weights[f"branch.{name}.W{i}"])
            if w_int.shape != (int(width), n_in):
                raise ValueError(
                    f"branch.{name}.W{i} is {w_int.shape}, expected {(int(width), n_in)}")
            dense = Dense(weights=w_int)
            lif = GatedCubaLIF(shape=(int(width),), gate=gate,
                               window_ticks=int(window_ticks), depth=i + 1,
                               du=du, dv=dv,
                               vth=_fixed_threshold(neuron["threshold"], step))
            previous_out.connect(dense.s_in)
            dense.a_out.connect(lif.a_in)
            processes[f"branch.{name}.dense{i}"] = dense
            processes[f"branch.{name}.lif{i}"] = lif
            meta["weight_step"][f"branch.{name}.W{i}"] = step
            meta["vth"][f"{name}_L{i}"] = _fixed_threshold(neuron["threshold"], step)
            meta["depth"][f"{name}_L{i}"] = i + 1
            previous_out = lif.s_out
            n_in = int(width)
        branch_last[name] = (previous_out, n_in, len(spec["widths"]))

    # ---------------------------------------------------------------- fusion
    # models/fusion.py concatenates branch outputs on the unit axis in
    # sorted(branch) order, then Dense -> LIF. Lava has no concatenate, but a
    # PyInPort SUMS every connection into it (PyInPortVectorDense.recv), so one
    # Dense per branch carrying that branch's COLUMN SLICE of the single fusion
    # weight matrix is exactly the same arithmetic. Quantising the full matrix
    # once and slicing the integers afterwards keeps all four slices on one
    # weight step -- quantising the slices independently would not.
    fusion_widths = manifest["fusion"]["widths"]
    if len(fusion_widths) != 1:
        raise NotImplementedError(
            f"fusion has {len(fusion_widths)} layers; the Lava graph builds one")
    fusion_width = int(fusion_widths[0])
    w_fusion_int, fusion_step = lava_fixed_weights(weights["fusion.W0"])
    fusion_depth = max(d for _, _, d in branch_last.values()) + 1
    fusion_lif = GatedCubaLIF(
        shape=(fusion_width,), gate=np.ones(n_ticks_total, dtype=bool),
        window_ticks=int(window_ticks), depth=fusion_depth, du=du, dv=dv,
        vth=_fixed_threshold(neuron["threshold"], fusion_step))
    processes["fusion.lif0"] = fusion_lif
    meta["weight_step"]["fusion.W0"] = fusion_step
    meta["vth"]["fusion_L0"] = _fixed_threshold(neuron["threshold"], fusion_step)
    meta["depth"]["fusion_L0"] = fusion_depth

    offset = 0
    for name in branch_order:
        out_port, width, depth = branch_last[name]
        if depth + 1 != fusion_depth:
            raise ValueError(
                f"branch {name!r} is {depth} Dense hops deep but fusion expects "
                f"{fusion_depth - 1}; unequal branch depths would misalign the "
                "pipeline and silently compare different ticks."
            )
        slice_w = np.ascontiguousarray(w_fusion_int[:, offset:offset + width])
        dense = Dense(weights=slice_w)
        out_port.connect(dense.s_in)
        dense.a_out.connect(fusion_lif.a_in)
        processes[f"fusion.dense.{name}"] = dense
        offset += width
    if offset != w_fusion_int.shape[1]:
        raise ValueError(
            f"branch widths sum to {offset} but fusion.W0 has "
            f"{w_fusion_int.shape[1]} inputs")

    # --------------------------------------------------------------- readout
    w_read_int, read_step = lava_fixed_weights(weights["readout.W"])
    bias = weights["readout.b"] if "readout.b" in weights.files else np.zeros(
        w_read_int.shape[0])
    read_dense = Dense(weights=w_read_int)
    fusion_lif.s_out.connect(read_dense.s_in)
    readout = LeakyReadout(
        shape=(int(manifest["readout"]["n_outputs"]),),
        n_windows=int(n_windows), window_ticks=int(window_ticks),
        depth=fusion_depth + 1, warmup_ticks=warmup, average_last=average_last,
        voltage_decay=float(manifest["readout"]["voltage_decay"]),
        weight_step=read_step, bias=bias)
    read_dense.a_out.connect(readout.a_in)
    processes["readout.dense"] = read_dense
    processes["readout"] = readout
    meta["weight_step"]["readout.W"] = read_step
    meta["depth"]["readout"] = fusion_depth + 1

    meta["pipeline_depth"] = fusion_depth + 1
    meta["n_steps"] = n_ticks_total + fusion_depth + 1
    meta["warmup_ticks"] = warmup
    meta["average_last"] = average_last
    return processes, manifest, meta


def torch_spike_counts(torch_model, inputs, arrival_masks) -> dict[str, int]:
    """Per-layer spike totals from the float32 reference model, one forward."""
    import torch

    torch_model.eval()
    with torch.no_grad():
        torch_model(inputs, arrival_masks)
    return {k: int(v) for k, v in torch_model.spike_report().items()}


def _as_chunks(sample_batch):
    """Normalise ``sample_batch`` to an iterable of ``(inputs, masks)`` pairs.

    A pair is one chunk; anything else is assumed to already be an iterable of
    them. Chunking exists for memory, not for speed: the full 687-window test
    split is ~700 MB of input tensors on the torch side and the same again in
    the Lava ring buffers, and CubaLIF's per-tick counters are reset at the top
    of every ``forward``, so chunk totals have to be accumulated by the caller
    rather than read off the last one.
    """
    if isinstance(sample_batch, tuple) and len(sample_batch) == 2 \
            and isinstance(sample_batch[0], dict):
        return [sample_batch]
    return sample_batch


def verify_equivalence(torch_model, manifest_path, sample_batch, tolerance: float = 0.02):
    """Check the Lava graph reproduces the PyTorch spike trains.

    Compares PER-LAYER spike counts -- float32 PyTorch against the fixed-point
    Lava graph -- over the same windows, and reports the relative difference
    per layer against ``tolerance``.

    ``sample_batch`` is ``(inputs, arrival_masks)`` where ``inputs`` maps
    modality -> ``[B, n_units, T]`` (what TickGridDataset/multirate_collate
    yields) and ``arrival_masks`` maps modality -> ``[T]`` bool.

    Skipped rather than faked when lava is unavailable. A skipped check is a
    known gap; a check that silently returns True is a false assurance, and this
    one underwrites every energy number in the paper.

    RELATIVE DIFFERENCE IS TAKEN AGAINST THE TORCH COUNT, which is the reference
    the network was trained under. A layer that is silent in both models is
    reported as 0.0 difference; a layer silent in only one is reported as
    infinite rather than skipped, because "the fixed-point layer never fires"
    is the single most important way this check can fail.
    """
    if not lava_available():
        return {"status": "skipped", "reason": f"lava requires Python {PYTHON_REQUIREMENT}"}

    import torch

    from .run_sim import run_simulation

    torch_model.eval()
    torch_counts: dict[str, float] = {}
    lava_counts: dict[str, float] = {}
    torch_predictions, lava_predictions, sims = [], [], []
    neuron_updates = 0
    n_windows_total = 0
    window_ticks = 0

    for inputs, masks in _as_chunks(sample_batch):
        any_modality = next(iter(inputs.values()))
        batch, _, window_ticks = any_modality.shape
        n_windows_total += batch

        with torch.no_grad():
            torch_predictions.append(torch_model(inputs, masks).detach().cpu().numpy())
        # CubaLIF.reset_counters() runs at the top of every forward, so these are
        # this chunk's counts and have to be summed, not read at the end.
        for layer, count in torch_model.spike_report().items():
            torch_counts[layer] = torch_counts.get(layer, 0.0) + float(count)
        neuron_updates += int(torch_model.neuron_updates())

        # Windows laid end to end on one tick axis; every layer resets on its
        # own window boundary, so this is B independent windows run through one
        # graph, not one long window.
        spike_inputs = {
            m: np.concatenate(
                [t[b].detach().cpu().numpy().astype(np.int32) for b in range(batch)],
                axis=1)
            for m, t in inputs.items()
        }
        mask_arrays = {
            m: np.asarray(v.detach().cpu().numpy() if torch.is_tensor(v) else v,
                          dtype=bool).reshape(-1)
            for m, v in masks.items()
        }

        sim = run_simulation(manifest_path, spike_inputs, arrival_masks=mask_arrays,
                             n_windows=batch, window_ticks=window_ticks)
        for layer, count in sim["spike_counts"].items():
            lava_counts[layer] = lava_counts.get(layer, 0.0) + float(count)
        lava_predictions.append(sim["predictions"])
        sims.append({k: v for k, v in sim.items() if k != "predictions"})
        log.info("chunk of %d windows done (%d total): %.1fs of simulation",
                 batch, n_windows_total, sim["wall_clock_s"])

    batch = n_windows_total
    rows = []
    worst = 0.0
    for name in sorted(set(torch_counts) | set(lava_counts)):
        t_count = float(torch_counts.get(name, float("nan")))
        l_count = float(lava_counts.get(name, float("nan")))
        if t_count == 0.0 and l_count == 0.0:
            rel = 0.0
        elif t_count == 0.0:
            rel = float("inf")
        else:
            rel = abs(l_count - t_count) / t_count
        rows.append({
            "layer": name,
            "torch_float32": t_count,
            "lava_fixed_point": l_count,
            "relative_difference": rel,
            "within_tolerance": bool(rel <= tolerance),
        })
        if rel > worst:
            worst = rel

    total_torch = sum(r["torch_float32"] for r in rows)
    total_lava = sum(r["lava_fixed_point"] for r in rows)
    total_rel = abs(total_lava - total_torch) / total_torch if total_torch else float("inf")

    # Chunk-invariant fields (weight steps, thresholds, decays, pipeline depth)
    # are identical across chunks and taken from the last; everything that
    # accumulates is accumulated, and the per-chunk fields are renamed so a
    # reader cannot mistake the final chunk's size for the run's.
    merged = dict(sims[-1])
    merged.pop("n_windows", None)
    merged["n_windows_total"] = int(batch)
    merged["n_steps_per_chunk"] = [int(s["n_steps"]) for s in sims]
    merged["n_windows_per_chunk"] = [int(s["n_windows"]) for s in sims]
    merged["n_steps"] = sum(int(s["n_steps"]) for s in sims)
    merged["spike_counts"] = {k: int(v) for k, v in lava_counts.items()}
    merged["n_chunks"] = len(sims)
    merged["wall_clock_s"] = sum(s["wall_clock_s"] for s in sims)
    merged["u_wraparound_risk"] = {k: v for s in sims
                                   for k, v in s["u_wraparound_risk"].items()}
    merged["v_saturated_at_24bit_rail"] = sorted(
        {name for s in sims for name in s["v_saturated_at_24bit_rail"]})
    # Peak |u|,|v| is a max over the run, not a sum.
    merged["peak_state_uv"] = {
        layer: [max(s["peak_state_uv"][layer][i] for s in sims) for i in (0, 1)]
        for layer in sims[-1]["peak_state_uv"]
    }

    return {
        "status": "ok",
        "passed": bool(all(r["within_tolerance"] for r in rows)),
        "tolerance": float(tolerance),
        "worst_relative_difference": worst,
        "per_layer": rows,
        "total_spikes_torch_float32": total_torch,
        "total_spikes_lava_fixed_point": total_lava,
        "total_relative_difference": total_rel,
        "n_windows": int(batch),
        "window_ticks": int(window_ticks),
        "neuron_updates": int(neuron_updates),
        # Readout membrane potentials, [n_windows, n_outputs]. Kept out of
        # ``simulation`` because they are float arrays, not summaries, and the
        # caller decides whether they belong in a JSON report.
        "predictions": np.concatenate(lava_predictions, axis=0),
        "torch_predictions": np.concatenate(torch_predictions, axis=0),
        "simulation": merged,
    }
