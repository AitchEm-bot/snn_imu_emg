# Multi-Rate SNN for IMU + EMG Fusion

Spiking neural network with modality-specific spike encoders, reconciling the
mismatched sampling rates of EMG and IMU on NinaPro DB8, evaluated for energy and
latency against a conventional CNN under Lava neuromorphic simulation.

**Read [`ARCHITECTURE.md`](ARCHITECTURE.md) first.** It contains the design, the
three separable claims, and the full explanation of SynOps-based energy
estimation.

**Research question** (`VALIDATION.md` §0): *Which design factors govern the
accuracy and estimated energy cost of EMG+IMU finger-kinematics regression when
it must generalise across sessions — and does a spiking architecture change the
trade-off between them?* Every experiment varies one factor and reads accuracy
and energy; the final campaign that answers it at n = 12 is one command,
natively or in Docker (`RUNBOOK.md`), or notebook-driven on Google Colab with
Drive-backed checkpointing (`COLAB.md` — the currently planned vehicle).

> **⚠ `RESULTS.md` §1–10 are within-session numbers, superseded by §A.** They
> were measured under a split that held out repetitions rather than sessions, so
> acquisition 3 — DB8's designated holdout — was trained on. Everything from §A
> on holds A3 out as a whole session and re-calibrates on its first repetition
> (`configs/data.yaml`). The headline claim did not survive the re-measurement;
> what did is in `RESULTS.md` §7 and `EXPERIMENTS.md`.

---

## Setup

### Google Colab — the validation campaign

Open `notebooks/colab_campaign.ipynb` on Colab (Pro, **CPU high-RAM** runtime)
and follow `COLAB.md`: Google Drive is the persistent disk, results sync every
10 minutes, every stage resumes after a disconnect. Written to be run by
someone who does not own the code. If an AI assistant is helping with the run,
hand it `OPERATOR.md` — the same rules as a self-contained AI briefing.

### Docker — the same campaign on a dedicated box

```bash
docker compose build                      # once; runs the test suite inside the image
docker compose run --rm sie --dry-run     # plan + preflight, nothing runs
docker compose up -d && docker compose logs -f
```

CPU-only image pinned to the versions the results were produced with;
`data/` and `results/` are bind-mounted so nothing lives in the container.
Everything else in this section is the native path. Details: `RUNBOOK.md`.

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
winget install Python.Python.3.10          # worked without elevation on Win 11
py -3.10 -m venv ..\.venv310               # OUTSIDE the repo -- see note below
..\.venv310\Scripts\pip install lava-nc lava-dl pyyaml
..\.venv310\Scripts\python scripts\05_run_lava_sim.py
```

**Both venvs live outside the repository**, alongside `..\.venv311`. A venv is
~28,000 files; inside the working tree it is invisible to git (it is in
`.gitignore`) but *not* to IDE file watchers, search indexers or antivirus,
which walk it on every change and make the editor crawl. Keeping it one level up
costs nothing and removes the problem at the source.

Installed and verified here: **Python 3.10.11, lava-nc 0.10.0, lava-dl 0.6.0**
(pulling torch 2.3.1+cpu, numpy 1.26.4). Lava's CPU runtime ran natively on
Windows 11 — the WSL2 fallback below was not needed.

**What you lose without it:** SynOps are counted from the float32 PyTorch model
rather than from fixed-point hardware semantics. Every energy figure is labelled
an estimate either way (they are derived from published per-operation constants,
not measured on a chip). The script reports the gap and exits 0 rather than
failing — it is a fidelity check, not a correctness gate.

**How large is that gap? Measured: −0.047% on energy, −0.0004 on R².**
`verify_equivalence` compares per-layer spike counts float32-vs-fixed-point over
687 windows × 222 ticks and passes at rel tol 0.02 (total 3,614,016 vs 3,608,641;
worst layer 0.0051). Negative controls confirm it can fail — an ungated graph
fails 7 of 9 layers, 4-bit weights 8 of 9. So the fixed-point step is worth
running for fidelity, but it does not move any headline number.

**This is a simulator, not a chip.** Lava reproduces Loihi-1 semantics (8-bit
synapses, 24-bit membrane state, 12-bit decay), not its silicon or its timing. It
firms up **energy** fidelity and says nothing about latency.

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
python scripts/01_decimate_cache.py            # -> ~154 MB/file (6.5x), evicts raw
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

**All three were re-measured cross-session on 2026-08-21. See `RESULTS.md` §A.**
**Where this leaves the project, and what to do next: `DIRECTIONS.md`.**
**The pre-registered final campaign: `VALIDATION.md`.**

| | Claim | Where it is tested | Outcome |
|---|---|---|---|
| **C1** | Modality-specific encoders reconcile mismatched rates | `07_ablation_rates.py` | **NOT SUPPORTED** |
| **C2** | Lower energy than standard AI | `06_energy_latency_report.py` | **≈1.8×** at matched median accuracy, after tuning the SNN (was 4.4×–5.7× under a broken split; see RESULTS.md A.14–A.15) |
| **C3** | Lower latency | `metrics/latency.py` | **NOT SUPPORTED** — 200 ms both |
| — | *the goal: higher accuracy AND lower energy* | — | **NOT ACHIEVED** |

The re-measurement moved C2 from 4.4×–5.7× to **1.22×**, because the CNN it had
been "matched" against was only matched under a within-session protocol. Against
a genuinely accuracy-matched CNN — **4,638 parameters against the SNN's
221,458** — the SNN does 4.18× more operations, which consumes most of the 5.11×
advantage an accumulate holds over a multiply-accumulate. A CNN using **only the
IMU** (R² 0.6743) beats the full SNN (0.5544) using every sensor.

Two findings did survive, and neither is about the architecture:

- **Protocol.** Within-session evaluation reports R² ~0.85 where the same weights
  score **~0.10** cross-session, recovering to ~0.55–0.69 after a few seconds of
  recalibration. Shown on both architectures, so it is a property of the problem.
- **Sensors.** The IMU carries the signal; **EMG adds ~0.02 R²** on top of it.
  DB8's 16 IMUs sit co-located with the EMG electrodes on the muscle bellies, so
  they read mechanical muscle activity, not just limb pose.

**The comparison is not yet fair to the SNN.** The CNN has been swept across 13
widths (3,094 → 1,260,818 parameters); the SNN has been run at exactly one size
with one encoder configuration, and `configs/encoders.yaml`'s own instruction to
sweep the threshold has never been followed. `RESULTS.md` §A.8 lists the
untouched knobs.

C1 was the intended novelty. The ablation (3 arms × 3 seeds) falsified it:
decimating every stream to 74 Hz matches multi-rate clocking on accuracy at
**2.51× less estimated energy**, and multi-rate sits on the controls'
accuracy–energy line to within 0.08 seed SD. C3 fails because both architectures
wait the same 200 ms window. **C2 is what survives** — and ~89% of even that is
the generic fact that an accumulate is cheaper than a multiply-accumulate.

Read `RESULTS.md` for the numbers and `ARCHITECTURE.md` §7–§8 for the reasoning.

---

## Things that will bite

- **Energy is threshold-dependent.** The EMG delta threshold sets the spike rate,
  which sets the SynOps, which sets the joules. Never report one hand-picked
  value — sweep `encoders.yaml → delta.sweep_percentiles` and report the
  accuracy–energy curve.
- **Wall-clock latency loses to the CNN, and so does algorithmic latency.**
  Measured: 200.0 ms algorithmic for *both* models (they wait the same window),
  and 23.26 vs 0.11 ms/sample in software — the CNN is ~212× faster. The software
  figure measures a Python simulation of Loihi semantics, not the method. Report
  the two separately, label both, and **claim no latency advantage.**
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
raw → 345 MB decimated cache).

| step | state |
|---|---|
| `00_download_db8.py` | works — direct HTTP, no login, resumable. 2.25 GB in ~7 min |
| `01_decimate_cache.py` | works — 2 kHz → native rates, **6.5× smaller** (345 MB) |
| `02_encode_preview.py` | works — duty cycles emg 1.000 / acc 0.131 / mag 0.063 |
| `03_train_snn.py` | works — **0.5544** calibrated cross-session (0.822 was within-session) |
| `04_train_cnn.py` | works — 13 widths; the only matched point is **x0.06** (4,638 params) |
| `05_run_lava_sim.py` | **works** — fixed-point equivalence PASSES (rel diff 0.0015) |
| `06_energy_latency_report.py` | works — **≈1.8×** at matched median accuracy after the fair SNN sweep (§A.15; 1.22× before it, §A.3) |
| `07_ablation_rates.py` | **run to completion**, 3 arms x 3 seeds — **C1 not supported** |
| `08_aggregate_ablation.py` | works — per-arm mean±std, verdict, figure |
| `10_aggregate_subjects.py` | works — the factor table, tested on a synthetic results tree |
| `11_figures.py` | works — the five pre-registered figures from `summary.json`, sha-stamped, tested |
| `12_diagnose_subject.py` | works — non-finite/degenerate-channel report per subject; found S5's shipped NaN (`ANOMALIES.md`) |
| `tests/` | **114 passing** |

Per-split budgets: `--max-windows` is the *training* budget; `--max-val-windows`
and `--max-test-windows` cap the others; test is the whole of A3 unless capped
(13,218 windows strict; rep 2 only under calibration).

**Where the numbers stand** (subject 1, cross-session, calibrated): the SNN's
ceiling is ~0.65 median R² against the CNN's 0.77; at matched median accuracy
the SNN is ≈1.8× cheaper (estimated); the IMU carries the signal and EMG adds
~0.02; calibration on a few seconds of the new session is worth more than any
architectural choice. `RESULTS.md` §7 is the claim table; `VALIDATION.md`
pre-registers how each claim is settled at n = 12.

**Every energy figure is an estimate** from operation counts × published
per-operation constants. No neuromorphic silicon was used. The counts are now
cross-checked at fixed point in the Loihi simulator (−0.047% energy, −0.0004 R²).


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
