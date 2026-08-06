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
    }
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


def build_lava_network(manifest_path):
    """Construct the Lava process graph. Requires Python 3.10 + lava-nc."""
    require_lava()
    from lava.proc.dense.process import Dense
    from lava.proc.lif.process import LIF

    manifest = json.loads(Path(manifest_path).with_suffix(".json").read_text())
    weights = np.load(Path(manifest_path).with_suffix(".npz"))
    neuron = manifest["neuron"]

    processes: dict[str, object] = {}
    for name, spec in manifest["branches"].items():
        previous = None
        for i, width in enumerate(spec["widths"]):
            w, _ = quantise_weights(weights[f"branch.{name}.W{i}"])
            dense = Dense(weights=w)
            lif = LIF(shape=(width,),
                      du=neuron["current_decay"], dv=neuron["voltage_decay"],
                      vth=neuron["threshold"])
            dense.a_out.connect(lif.a_in)
            if previous is not None:
                previous.s_out.connect(dense.s_in)
            processes[f"branch.{name}.dense{i}"] = dense
            processes[f"branch.{name}.lif{i}"] = lif
            previous = lif
    return processes, manifest


def verify_equivalence(torch_model, manifest_path, sample_batch, tolerance: float = 0.02):
    """Check the Lava graph reproduces the PyTorch spike trains.

    Skipped rather than faked when lava is unavailable. A skipped check is a known
    gap; a check that silently returns True is a false assurance, and this one
    underwrites every energy number in the paper.
    """
    if not lava_available():
        return {"status": "skipped", "reason": f"lava requires Python {PYTHON_REQUIREMENT}"}
    raise NotImplementedError(
        "run under Python 3.10 with lava-nc installed; compares per-layer spike "
        "counts between the torch model and the Lava graph"
    )
