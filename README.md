# Multi-Rate SNN for IMU + EMG Fusion

Spiking neural network with modality-specific spike encoders, reconciling the
mismatched sampling rates of EMG and IMU on NinaPro DB8, evaluated for energy and
latency against a conventional CNN under Lava neuromorphic simulation.

**Read [`ARCHITECTURE.md`](ARCHITECTURE.md) first.** It contains the design, the
three separable claims, and the full explanation of SynOps-based energy
estimation.

---

## Setup

### Python 3.11 runs everything except the Loihi simulation

The pipeline was restructured so that **lava is optional**. The CUBA-LIF dynamics
Loihi implements are written directly in PyTorch (`src/sie/models/neurons.py`)
with a surrogate gradient, so download, decimation, encoding, training, energy
accounting and the CNN comparison all run on a normal interpreter:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install numpy scipy pandas torch pyyaml matplotlib pytest
```

**Why this matters.** `lava-nc` and `lava-dl` both pin `>=3.10,<3.11`. If lava-dl
SLAYER were the only training path, a single unavailable interpreter would block
every result in the project — including the ones that have nothing to do with
Loihi. Now it blocks exactly one optional step.

### Python 3.10, only for `scripts/05_run_lava_sim.py`

```
lava-nc 0.10.0   requires_python  >=3.10,<3.11
lava-dl 0.6.0    requires_python  >=3.10,<3.11
```

This machine has 3.14.5 and 3.11.9. To enable the hardware-faithful simulation:

```powershell
winget install Python.Python.3.10
py -3.10 -m venv .venv310
.venv310\Scripts\pip install lava-nc lava-dl
.venv310\Scripts\python scripts\05_run_lava_sim.py
```

**What you lose without it:** SynOps are counted from the float32 PyTorch model
rather than from fixed-point hardware semantics. The counts are close but not
identical, and every energy figure is labelled an estimate either way (they are
derived from published per-operation constants, not measured on a chip). The
script reports the gap and exits 0 rather than failing — it is a fidelity check,
not a correctness gate.

**If Lava misbehaves on Windows** — its CPU backend is developed primarily on
Linux — fall back to WSL2:

```powershell
wsl --install -d Ubuntu
```

---

## Data

**No manual download.** DB8 is served over plain HTTP with no login, no
registration and no license click-through, and the server honours Range requests
so transfers resume.

```powershell
python scripts/00_download_db8.py --dry-run    # list files + total size
python scripts/00_download_db8.py              # subject 1, 3 files, ~3 GB
python scripts/01_decimate_cache.py            # -> ~50 MB/file, evicts raw
```

Each raw `.mat` is ~1.0 GB because NinaPro ships every channel upsampled to
2 kHz. `01_decimate_cache.py` restores the native rates and deletes the raw file
once its cache verifies, so peak disk use stays near one raw file.

Scale beyond the prototype by editing `configs/data.yaml → scope.subjects`
(1–10 able-bodied, 11–12 transradial amputees). All 12 subjects is ~36 GB raw,
~1.8 GB cached.

---

## Pipeline

```
00_download_db8.py           fetch (resumable)
01_decimate_cache.py         2 kHz -> native rates: emg 1111, acc/gyro 148,
                             mag 74, glove 100 -- restores the rate mismatch
                             NinaPro erased
02_encode_preview.py         spike rasters, firing rates, theta calibration
03_train_snn.py              SLAYER training (CPU default, --device cuda opt-in)
04_train_cnn.py              baseline on the resample_common view
05_run_lava_sim.py           export to Lava, run CPU sim with probes
06_energy_latency_report.py  SynOps/MACs -> energy, algorithmic + wall-clock latency
07_ablation_rates.py         claim C1: native multi-rate vs resample-to-common
```

---

## The three claims

| | Claim | Where it is tested |
|---|---|---|
| **C1** | Modality-specific encoders reconcile mismatched rates | `07_ablation_rates.py` |
| **C2** | Lower energy than standard AI | `06_energy_latency_report.py` |
| **C3** | Lower latency | `metrics/latency.py` |

C1 is the novelty. C2 and C3 are the standard neuromorphic claims and the ones
reviewers attack — ARCHITECTURE.md §7 and §8 are written to survive that.

---

## Things that will bite

- **Energy is threshold-dependent.** The EMG delta threshold sets the spike rate,
  which sets the SynOps, which sets the joules. Never report one hand-picked
  value — sweep `encoders.yaml → delta.sweep_percentiles` and report the
  accuracy–energy curve.
- **Wall-clock latency will lose to the CNN.** Lava's CPU simulator is not an
  inference engine. Report algorithmic latency separately and label both.
- **Every joule here is an estimate**, derived from operation counts and published
  per-operation energies. No Loihi silicon is involved. That belongs in the
  abstract, not a footnote.
- **Fit encoders on the training split only.** Calibrating a threshold on test
  data leaks the test distribution into the spike rate and therefore into the
  energy number.
- **Energy is only comparable at matched accuracy.** `06_energy_latency_report.py`
  refuses the headline table when the mean-R² gap exceeds tolerance, and prints
  the Pareto frontier instead.

---

---

## Status

Everything below has been run end to end on subject 1 (3 acquisitions, 2.25 GB
raw → 330 MB decimated cache).

| step | state |
|---|---|
| `00_download_db8.py` | works — direct HTTP, no login, resumable. 2.25 GB in ~7 min |
| `01_decimate_cache.py` | works — 2 kHz → native rates, 20× smaller |
| `02_encode_preview.py` | works — duty cycles emg 1.000 / acc 0.131 / mag 0.063 |
| `03_train_snn.py` | works — **test mean R² 0.822** (18 DOFs, 45 epochs, CPU) |
| `04_train_cnn.py` | works — width sweep found matched points at x0.25 and x0.35 |
| `05_run_lava_sim.py` | skips cleanly without Python 3.10, reports the gap |
| `06_energy_latency_report.py` | works — **5.7x energy ratio at matched accuracy** |
| `07_ablation_rates.py` | controls repaired (they raised before); not yet run to completion |
| `tests/` | 20 passing |

The SNN converged at 45 epochs (val R² plateaued ~0.851, test 0.822). Two CNN
widths land inside the 0.02 fairness limit, so the energy comparison is legitimate:
**5.7x lower estimated energy at matched accuracy**. Read `RESULTS.md §3` for the
four caveats that bound that number — in particular, the unmatched comparisons
would have given 14x, 39x or 121x, and the gate exists to stop any of those
becoming the headline.


## Layout

```
configs/     data, encoders, snn, cnn_baseline, energy  (all behaviour lives here)
src/sie/     data/ encoding/ models/ neuromorphic/ metrics/ train/ viz/
scripts/     00 -> 07, run in order
data/        raw/ interim/ processed/   (gitignored)
results/     figures/ tables/ models/ logs/
paper/       manuscript assets
tests/
```

Implemented and runnable: `data/download.py`, `data/matio.py`, `data/decimate.py`,
`encoding/{base,delta,rate,clock}.py`, `metrics/{synops,energy,macs}.py`.
Everything else is a specified stub — signatures, contracts and the reasoning are
in place; the bodies are not.
