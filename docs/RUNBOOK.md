# Runbook — a dedicated machine

> **Note, 30 December 2026.** The original run has finished. To repeat it, start with
> the [README](../README.md).

Everything needed to go from a clean checkout to the factor table that answers
the research question (`VALIDATION.md` §0), on a machine you have for 48–96
hours and cannot come back to.

> **Running on Google Colab instead?** That is the currently planned vehicle
> (the university machine fell through) — use **`COLAB.md`**, which wraps the
> same stages with Drive-backed persistence. This runbook remains the
> reference for any dedicated Linux/Windows box.

**One command runs the whole campaign.** Two ways to issue it:

```bash
# A. Docker (recommended on the university box: nothing to install but Docker)
git clone <this repo> && cd snn_imu_emg
docker compose build                       # ~5 min once; runs the test suite inside
docker compose run --rm sie --dry-run      # plan + preflight, nothing runs
docker compose up -d && docker compose logs -f

# B. Native (what the laptop results were produced with)
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
./scripts/run_uni.sh --dry-run && ./scripts/run_uni.sh
```

Either way it is **resumable**: every training script checkpoints each epoch and
resumes from disk, and completed jobs are skipped on their output files. If the
machine reboots or is reclaimed, issue the same command again.

---

## Before you go — do these on your own machine

| | check | why |
|---|---|---|
| 1 | `docker compose build` succeeds | the build runs `pytest tests` inside the image; a red suite never becomes an image |
| 2 | `docker compose run --rm sie --dry-run` | prints every stage's pending job count and fails loudly on missing deps; runs nothing |
| 3 | natively: `pytest tests/ -q` → **106 passed** | the run script refuses to start if this fails |
| 4 | natively: `pip install -r requirements.txt` includes `h5py requests` | `h5py` reads DB8's MATLAB v7.3 files and `requests` fetches them — without both, stage 1 dies in the first hour (the image has them) |

Nothing about the data needs preparing: **no data is committed.** DB8 is a ~36 GB
public download from `ninapro.hevs.ch`, fetched by stage 1 into `data/`, which
is bind-mounted into the container. Only results, configs and code are in the
repo. Stage 6 needs no config edit any more: `configs/data_multisubject.yaml`
carries the per-subject normalisation and a test keeps it identical to
`data.yaml` otherwise.

---

## What it runs, and why

One stage per factor of the research question. Sized from what was measured on
subject 1 (`RESULTS.md` §A); approximate wall clock on 16 cores:

| stage | factor | what | ~time | claim |
|---|---|---|---|---|
| `data` | — | download + decimate 12 subjects | 5 h | ~36 GB raw → ~4 GB cache |
| `baseline` | evaluation protocol | SNN f4@1111 + CNN, **3 seeds each**, scored at all three protocol levels in both calibration variants, per subject | 16 h | V1; the models V2/V3 read |
| `energy` | architecture | SynOps over the calibrated held-out session + CNN MACs, per subject × seed | <1 h | V2 matched pairs, V3 ceiling (matching done by `scripts/10` under the pre-registered rule) |
| `modality` | sensor set | EMG-only / IMU-only / 8-IMU CNN per subject, scored cross-session | 5 h | V4: does the sensor finding hold, esp. for amputees |
| `c1` | temporal encoding | 3-arm rate ablation, cross-session, 3 seeds × 4 subjects, inputs-only re-score | 8 h | V5: the controls that were only ever run within-session |
| `pretrain` | training data | leave-one-subject-out SNN, scored zero-shot on the held-out person | 10 h | V6: the accuracy bet |
| `collect` | all | the factor table; refuses mismatched protocols | <1 h | `results/uni/summary.json` |
| | | **total** | **~46 h** | **ask for the 96 h slot, or two 48 h slots** |

Run one stage at a time with `--stage energy` (`docker compose run --rm sie --stage energy`).

### What it deliberately does *not* run

**No 36,000 or 72,000-window budgets.** A 16× increase in training data moves
calibrated cross-session accuracy by **≤0.08 R²**, and the optimum is **8,000** —
independently the largest budget whose 200 ms windows don't overlap at 20 ms
stride (§A.4). Bigger budgets buy near-duplicate windows at full price.

**The 3-arm rate ablation is BACK, but only cross-session and only on 4
subjects** (stage `c1`). The within-session version answered C1 negatively; the
sweep (A.15) found the opposite sign cross-session, so the controls must be
re-run under the honest protocol before §5 is quoted (VALIDATION.md V5).

**No fine-tuning on the held-out subject** in stage `pretrain`. Zero-shot
transfer is the manufacturable-device question (VALIDATION.md rule 10);
fine-tuning would be a separate row.

---

## Knobs

All are environment variables — no file edits needed, same names for both paths:

```bash
SIE_SUBJECTS="1 2 3"     ./scripts/run_uni.sh      # subset
SIE_WINDOWS=4000         ./scripts/run_uni.sh      # smaller budget if hours are tight
SIE_JOBS=8               ./scripts/run_uni.sh      # cap parallelism
SIE_PYTHON=/opt/py311/bin/python ./scripts/run_uni.sh

SIE_SUBJECTS="1 2 3"     docker compose up -d      # identical inside the container
```

**On hardware:** the SNN forward pass is a 222-tick Python loop over small
layers, so it is bound by per-operation dispatch, not arithmetic — measured **56
windows/s on one thread, 50 on sixteen, 34 on an RTX 4060.** CUDA is *slower*,
because each forward launches ~2,000 tiny kernels. Every worker is therefore
single-threaded and parallelism comes from running many processes.

> **More cores buy breadth. Nothing makes a single run faster, and a better GPU
> is worth nothing here.** Ask for core count, not for a GPU.

---

## Docker

The image (`Dockerfile`) is `python:3.11-slim` plus the CPU build of torch,
pinned to the versions every laptop result was produced with (torch 2.13.0,
numpy 2.4.6, scipy 1.17.1). `scripts/run_uni.sh` is the entrypoint, so anything
after the service name is passed straight to it. `data/` and `results/` are
bind mounts from the checkout — **they are on the host disk, not in the
container**, so `docker compose down`, a rebuild or a reboot lose nothing.

```bash
docker compose build                          # rebuild after any code change
docker compose run --rm sie --dry-run         # what would run
docker compose run --rm sie --stage baseline  # one stage, in the foreground
docker compose up -d                          # everything, detached
docker compose logs -f                        # follow; per-job logs in results/logs/uni/
docker compose stop                           # graceful: workers get SIGTERM, checkpoints are per epoch
docker compose up -d                          # ...and resume
```

Things that only apply inside a container:

- **Docker Desktop (Windows/macOS) caps the VM's cores and RAM** in
  Settings → Resources. Give it every core and most of the RAM, or `nproc`
  inside the container is small and `SIE_JOBS` follows it. Each worker peaks
  ~3.6 GB; 14 workers want ~50 GB.
- **After a host reboot the container does not restart itself** (a restart
  policy would loop forever once the run has completed and exits 0). Run
  `docker compose up -d` again; it resumes.
- On a **Linux host** the files written into `results/` are owned by root; if
  that matters, `sudo chown -R $USER results data` afterwards.
- `restart: "no"` and `init: true` are deliberate (see `docker-compose.yml`).

---

## If something goes wrong

| symptom | do this |
|---|---|
| machine rebooted | `docker compose up -d` (or re-run `./scripts/run_uni.sh`) — it resumes per-epoch |
| out of memory | lower `SIE_JOBS`; each worker peaks ~3.6 GB |
| a subject crashed | its log is `results/logs/uni/s<N>_*.log`; delete that subject's output file(s) to retry just it |
| a stage's scoring step failed | the trainer's output exists but the `protocol*.json` next to it doesn't; re-run the stage — training is skipped, scoring is retried |
| preflight prints `CORES 1` or `JOBS 1` on a big machine | Docker Desktop resource cap (raise it in Settings → Resources), or set `SIE_CORES`/`SIE_JOBS` explicitly. The other cause — GNU `nproc` honouring `OMP_NUM_THREADS=1` — is fixed in `_env.sh` and pinned by a test; it would have run the campaign serially |
| slot ending early | run `--stage collect` — the aggregate refuses to average across mismatched protocols and reports partial results with explicit `n` |

**If time runs out, the stage order is the priority order.** `baseline` +
`energy` + `modality` alone are a complete, publishable answer to the first
four claims at n=12. `pretrain` is the bet.

---

## What comes back

- `results/uni/summary.json` — **the factor table**: one block per factor
  (protocol, architecture, sensors, encoding, training data), mean ± SD across
  subjects with n on every row, seeds averaged within subject first, median
  per-DOF R², calibrated-inputs-only headlined, matched pairs and brackets per
  subject under the 0.02 gate, **amputees (11, 12) broken out separately**
  because pooling them with ten able-bodied subjects hides the comparison a
  prosthesis depends on
- `results/uni/protocol_s<N>.seed<seed>.{io,both}.json` — per subject × seed × calibration variant (io = glove-less headline), all three protocol levels
- `results/uni/energy_s<N>.seed<seed>.json` — SynOps and MACs per prediction, 45 nm energy, **estimated**
- `results/uni/s<N>/<arm>/protocol.{io,both}.json` — sensor arms, scored cross-session
- `results/uni/c1/s<N>_<arm>_<seed>.{json,io.json}` — C1 arms: SynOps + calibrated-both from `07`, inputs-only from `09`
- `results/uni/pretrain_hold<N>/protocol.{io,both}.json` — the LOSO model scored on subject N
- `results/logs/uni/` — every log

Model checkpoints are gitignored (`results/uni/*/models/`, `results/uni/c1/*.pt`).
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
