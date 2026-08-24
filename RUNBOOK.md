# Runbook — the university machine

Everything needed to go from a clean checkout to results, on a machine you have
for 48–96 hours and cannot come back to.

**One command runs the whole campaign:**

```bash
git clone <this repo> && cd snn_imu_emg
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
./scripts/run_uni.sh
```

It is **resumable**: every training script checkpoints each epoch and resumes
from disk, and completed stages are skipped on their output files. If the machine
reboots or is reclaimed, re-run the same command.

---

## Before you go — do these on your own machine

| | check | why |
|---|---|---|
| 1 | `./scripts/run_uni.sh --dry-run` | prints the plan, runs nothing, and fails loudly on missing deps |
| 2 | `pytest tests/ -q` → **78 passed** | the run script refuses to start if this fails |
| 3 | `pip install h5py requests ptflops` | **missing right now.** `h5py` reads DB8's MATLAB v7.3 files and `requests` fetches them — without both, stage 1 dies in the first hour |
| 4 | decide `normalisation.per_subject` | must be `true` for stage 5 (see below) |

Nothing about the data needs preparing: **no data is committed.** DB8 is a ~36 GB
public download from `ninapro.hevs.ch`, fetched by stage 1. Only results, configs
and code are in the repo.

---

## What it runs, and why

Sized from what was measured on subject 1 (`RESULTS.md` §A). Approximate wall
clock on 16 cores:

| stage | what | ~time | why |
|---|---|---|---|
| `data` | download + decimate 12 subjects | 5 h | ~36 GB raw -> ~4 GB cache |
| `baseline` | SNN f4@1111 + CNN, **3 seeds each**, both scoring variants, per subject | 16 h | V1-V3: the n=12 evidence base |
| `modality` | EMG-only / IMU-only / 8-IMU per subject | 5 h | V4: does the sensor finding hold, esp. for amputees |
| `c1` | 3-arm rate ablation, cross-session, 3 seeds x 4 subjects | 8 h | V5: the controls that were only ever run within-session |
| `pretrain` | leave-one-subject-out pretraining | 10 h | V6: the accuracy bet |
| `collect` | aggregate; refuses mismatched protocols | <1 h | mean +/- SD, amputees broken out |
| | **total** | **~45 h** | **ask for the 96 h slot, or two 48 h slots** |

Run one stage at a time with `--stage baseline`.

### What it deliberately does *not* run

**No 36,000 or 72,000-window budgets.** A 16× increase in training data moves
calibrated cross-session accuracy by **≤0.08 R²**, and the optimum is **8,000** —
independently the largest budget whose 200 ms windows don't overlap at 20 ms
stride (§A.4). Bigger budgets buy near-duplicate windows at full price.

**The 3-arm rate ablation is BACK, but only cross-session and only on 4
subjects** (stage `c1`). The within-session version answered C1 negatively; the
sweep (A.15) found the opposite sign cross-session, so the controls must be
re-run under the honest protocol before §5 is quoted (VALIDATION.md V5).

---

## Knobs

All are environment variables — no file edits needed:

```bash
SIE_SUBJECTS="1 2 3"     ./scripts/run_uni.sh    # subset
SIE_WINDOWS=4000         ./scripts/run_uni.sh    # smaller budget if hours are tight
SIE_JOBS=8               ./scripts/run_uni.sh    # cap parallelism
SIE_PYTHON=/opt/py311/bin/python ./scripts/run_uni.sh
```

**On hardware:** the SNN forward pass is a 222-tick Python loop over small
layers, so it is bound by per-operation dispatch, not arithmetic — measured **56
windows/s on one thread, 50 on sixteen, 34 on an RTX 4060.** CUDA is *slower*,
because each forward launches ~2,000 tiny kernels. Every worker is therefore
single-threaded and parallelism comes from running many processes.

> **More cores buy breadth. Nothing makes a single run faster, and a better GPU
> is worth nothing here.** Ask for core count, not for a GPU.

---

## ⚠ Stage 5 (`pretrain`) needs a config change

Cross-subject pretraining pools people into one model. Set:

```yaml
# configs/data.yaml
normalisation:
  per_subject: true
```

Surface EMG amplitude is a property of the *person* — skin impedance, fat, muscle
mass, electrode contact all scale it. One z-score across pooled subjects
expresses subject A's contraction in subject B's units, and nothing downstream
can detect or undo it. With a single subject loaded the two paths are verified
bit-identical, so turning it on changes nothing already published.

---

## If something goes wrong

| symptom | do this |
|---|---|
| machine rebooted | re-run `./scripts/run_uni.sh` — it resumes per-epoch |
| out of memory | lower `SIE_JOBS`; each worker peaks ~3.6 GB |
| a subject crashed | its log is `results/logs/uni/s<N>_*.log`; delete that subject's output dir to retry just it |
| slot ending early | run `--stage collect` — the aggregate refuses to average across mismatched protocols and reports partial results with explicit `n` |

**If time runs out, the stage order is the priority order.** `baseline` alone is
a complete, publishable result at n=12. `pretrain` is the bet.

---

## What comes back

- `results/uni/summary.json` — mean ± SD across subjects, both protocols, both
  architectures, **amputees (11, 12) broken out separately** because pooling them
  with ten able-bodied subjects hides the comparison a prosthesis depends on
- `results/uni/protocol_s<N>.seed<seed>.{io,both}.json` — per subject × seed × calibration variant (io = glove-less headline)
- `results/uni/s<N>/` — checkpoints and per-run metrics
- `results/logs/uni/` — every log

Model checkpoints are gitignored (`results/probe/*/models/`, `results/uni/*/models/`).
**Commit the JSON, not the weights.**

---

## Standing constraints

These hold regardless of what the numbers do:

1. Never change experiment logic, splits, or the model to make results look
   better. Fix only environment, plumbing and bugs.
2. Keep the accuracy-fairness gate (`configs/energy.yaml → max_r2_gap = 0.02`).
   Never quote an energy ratio between models whose accuracy differs by more.
3. Label every energy and latency number **"estimated, not hardware-measured."**
4. If a result is negative, report it as-is. Several already are.
