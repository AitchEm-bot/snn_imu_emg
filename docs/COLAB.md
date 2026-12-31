# COLAB.md — running the validation campaign on Google Colab

> **Note, 30 December 2026.** Written for the person who ran the study in September
> 2026. All stages have since finished. To repeat the study, start with the
> [README](../README.md) and use this for the Colab steps. "Tell Hani" meant the
> repo owner; open a GitHub issue instead.
>
> **For the extra runs (from 31 December 2026)** use
> [`notebooks/extra_runs_full.ipynb`](../notebooks/extra_runs_full.ipynb) instead. It
> needs a GPU, so the CPU advice below does not apply to it.

Written for the researcher running this **without owning the code**. Everything
you need is in this file or one click away from it. The university machine fell
through, so Colab (ideally **Colab Pro**) is the vehicle; the science is
unchanged — the same pre-registered campaign, the same one command per stage.

> **Using an AI assistant to help you run this?** Give it **`OPERATOR.md`** —
> paste the whole file into the chat before asking anything. It carries the
> same rules and procedures as this guide, written as directives an AI can
> follow, including what it must refuse to do and when it must stop and ask
> Hani.

---

## 1. What this campaign is, in five minutes

The project asks one research question (`VALIDATION.md` §0):

> **Which design factors govern the accuracy and estimated energy cost of
> EMG+IMU finger-kinematics regression when it must generalise across sessions
> — and does a spiking architecture change the trade-off between them?**

Concretely: a spiking neural network (SNN) and a conventional CNN both predict
18 finger-joint angles from muscle (EMG) and motion (IMU) sensors, on the
public NinaPro DB8 dataset (10 able-bodied subjects + 2 transradial amputees).
Everything so far was measured on **one subject**; this campaign re-measures it
on **all twelve**, varying one design factor per stage:

| stage | factor | claim | the n=1 finding being tested |
|---|---|---|---|
| `baseline` | evaluation protocol & calibration | V1 | testing on a new session costs ~0.7 R²; input-side calibration recovers most of the *median* |
| `energy` | architecture: spiking vs conventional | V2 V3 | SNN ≈1.8× cheaper at matched accuracy, but capped ~0.12 below the CNN's best |
| `modality` | sensor set | V4 | the IMU carries the signal; EMG adds ~0.02 (amputees: unknown — the big question) |
| `c1` | temporal encoding / clock | V5 | the fast clock matters cross-session (74 Hz costs ~0.08) |
| `pretrain` | training data | V6 | untested: can other people's data close the accuracy gap? |
| `collect` | — | all | prints the factor table that answers the RQ |

**Either outcome is a result.** The evidence so far leans "the SNN is not the
right tool for this task"; the campaign is designed so a hostile reviewer would
believe *whichever* way it lands. Your job is to run it faithfully and record
what happens — not to make any number look better.

Where things are documented:

| document | what it holds |
|---|---|
| `VALIDATION.md` | **the contract**: the RQ, claims V1–V6, the frozen rules (§2) — read §0–§2 once |
| `COLAB.md` | this file — how to run it on Colab, audit it, and report it |
| `OPERATOR.md` | the same rules as an AI-assistant briefing — paste it whole into any AI chat helping with the run |
| `ANOMALIES.md` | the incident log (currently: subject 5's shipped NaN) and the entry template |
| `RUNBOOK.md` | the same campaign on a dedicated machine / Docker (reference) |
| `RESULTS.md` §A | the n=1 measurements the expected ranges below come from |
| `EXPERIMENTS.md` | one-line history of every experiment so far |

### The four standing rules (verbatim — they bind every session)

1. **Never change experiment logic, data splits, or the model to make results
   look better. Fix only environment/plumbing/bugs.**
2. **Keep the accuracy-fairness gate (`configs/energy.yaml → max_r2_gap =
   0.02`) — never quote an energy ratio between models whose accuracy differs
   by more than that.**
3. **Label every energy/latency number "estimated, not hardware-measured."**
4. **If a result is negative, report it as-is.**

What they mean in practice for you: never edit anything under `configs/`,
`src/` or `scripts/` to change a number; a weird number is a **finding to
record** (§8), not an error to fix; re-running is allowed only after a
*plumbing* failure (crash, out-of-memory, disconnect) and is always noted.

---

## 2. What you need

- A Google account with **Colab Pro** (~$10/mo). Free Colab caps sessions at
  ~12 h and disconnects aggressively; Pro allows up to ~24 h per session
  ([Colab FAQ](https://research.google.com/colaboratory/faq.html)). Pro is
  *not* "background execution" — **keep the browser tab open** while a cell
  runs, and glance at it every few hours.
- **~10 GB free Google Drive space** (the decimated data cache is ~4 GB;
  results, checkpoints and logs a few GB more). Drive is the campaign's
  persistent disk — the Colab VM itself is wiped at every session end.
- The repo: `https://github.com/AitchEm-bot/snn_imu_emg` (if it is private,
  see Troubleshooting: *git clone asks for credentials*).
- Roughly **a week of daily sessions** (see §5), mostly unattended.

## 3. Which runtime to pick (this matters a lot)

`Runtime → Change runtime type` → **CPU**, and tick **High-RAM** if offered.

- **Never pick a GPU.** The SNN's forward pass is a 222-step Python loop over
  tiny layers — measured **56 windows/s on one CPU thread, 50 on sixteen
  threads, 34 on an RTX 4060**. A GPU is *slower* and burns compute units.
  (The setup script installs the CPU-only torch wheel anyway, so a GPU could
  not be used even by accident.)
- Parallelism comes from running many **single-threaded processes**. The
  standard CPU runtime has ~2 vCPUs → almost everything runs serially. The
  high-RAM CPU runtime has ~8 vCPUs and ~50 GB RAM → ~6 workers. The dry-run
  cell prints `CORES` and `JOBS`; if it says `CORES 2`, you are on the wrong
  runtime type.

## 4. How to run it — every session looks the same

Open `notebooks/colab_campaign.ipynb` in Colab (File → Open notebook → GitHub
→ paste the repo URL, or upload the file). Then, **every session**:

1. Run cells **1–4** (mount Drive, clone/pull, pinned install + test suite,
   dry-run). They are idempotent and take ~5 minutes total. The dry-run shows
   what is already done (restored from Drive) and what is still pending.
2. Run **one stage cell** — the first stage in the table whose pending count
   is not zero. Leave it running; the cell streams `[stage] (n/total) ...`
   lines as jobs start and finish.
3. Before closing: run the **verify-Drive cell** (13) and check
   `sync_log.txt` shows a sync in the last ~10 minutes.

Everything is **resumable**: results sync to Drive every 10 minutes and once
at exit; trainers checkpoint every epoch; finished jobs skip on their output
files. If a session dies at hour 20, the next session repeats steps 1–2 and
loses at most ~10 minutes of compute.

**Ending a session deliberately?** `Runtime → Interrupt execution` on the
running cell, wait for `== final sync` to print, then close. (An unplanned
death is also fine — that's what the periodic sync is for.)

Rules of engagement:

- **One session at a time** against the Drive folder. Two VMs syncing the same
  folder will corrupt each other's progress silently.
- **All campaign numbers must come from Colab.** Do not copy result files
  produced on any other machine into the Drive folder — the platform (Linux,
  pinned CPU wheels) is part of the measurement's provenance.
- `SIE_SUBJECTS` may be used to split the per-subject stages (`data`,
  `baseline`, `energy`, `modality`, `emg`) across sessions, e.g.
  `SIE_SUBJECTS="1 2 3 4" bash scripts/run_colab.sh --stage emg`. **Never** use
  it on `--stage pretrain`: it changes which subjects the LOSO models *train
  on*, which is experiment logic (`VALIDATION.md` rule 10).

## 5. How long will this take

Anchors: the campaign is ~46 h on 16 laptop-class cores (≈14 workers).
Colab's ~8 vCPUs give ~6 workers, each perhaps 1.0–1.5× slower. So:

| stage | pending jobs (full campaign) | rough wall clock on high-RAM CPU | sessions |
|---|---|---|---|
| `data` | 12 subjects | 3–6 h (mostly download speed) | part of 1 |
| `baseline` | 72 training + 72 scoring | 30–45 h | ~2 |
| `energy` | 36 | 1–2 h | part of 1 |
| `modality` | 36 + 72 scoring | 8–12 h | part of 1 |
| `c1` | 36 + 36 scoring | 14–20 h | ~1 |
| `pretrain` | 12 + 24 scoring | 25–55 h (RAM-limited, see the cell) | 1–2 |
| `emg` (V7) | 72 training + 72 scoring + 36 energy | 12–20 h | 1–2 |
| `collect` | 1 | minutes | — |
| **total** | | **~80–140 h** | **~5–7 sessions** |

> **Actual, for the record:** the campaign took **~270 h** (2026-09-04 → 09-20),
> roughly double this estimate, on ~8 vCPUs plus a subject-5 re-run. Budget
> generously. **Stages `data` → `pretrain` are COMPLETE** (`RESULTS.md` §B);
> only **`emg`** remains, and it is the lightest training stage — EMG-only runs
> one SNN branch instead of four.

**Calibrate after the first hour** instead of trusting this table: count the
`(n/total)` lines the cell has printed, divide elapsed time by jobs finished,
multiply by jobs remaining. Update Hani if a stage projects >2× the estimate.

**If time runs out, the stage order is the priority order** — `baseline` +
`energy` + `modality` alone settle V1–V4, which is a complete paper.
`collect` can be run at any point for a partial factor table.

## 6. What results to expect (and when to be surprised)

All anchors are **subject 1 only** (`RESULTS.md` §A) — the whole point of the
campaign is to find out whether they hold across twelve people. A number
outside these ranges is **a finding to record, never an error to fix**. The
metric everywhere is the **median per-DOF R²** under **calibrated inputs-only**
scoring (the glove-less headline), unless said otherwise.

| claim | anchor (n=1) | unsurprising at n=12 | surprising — record in ANOMALIES.md and tell Hani |
|---|---|---|---|
| V1 protocol | within-session val ~0.78–0.85; strict median far lower (0.05–0.45, volatile); calibrated medians 0.65–0.77 | same ordering for every subject: within > calibrated > strict | any subject where strict ≈ calibrated; calibrated medians < 0.3 for many able-bodied subjects |
| V2 ratio | SNN f4 ≈968 nJ vs CNN ×0.06 ≈1,756 nJ → **≈1.8×** at matched accuracy; earlier bracket 1.2–3.3× | matched ratios ~1–3×; several subjects matching **nothing** inside the 0.02 gate (bracket rows) — brackets are normal | matched ratios >5× or <1×; every subject bracketing (no ratio quotable at all) |
| V3 ceiling | SNN ≤0.65 vs best CNN ~0.77 → gap ~0.12 | gaps 0.05–0.20, SNN reaching the best CNN in 0/12 subjects | **any subject where the SNN comes within 0.02 of the best CNN — this kills the ceiling claim and is a headline result** |
| V4 sensors | IMU-only ≈ full (−0.0…−0.05); EMG-only much worse (−0.1…−0.3); 8 IMUs ≈ 16 (−0.03) | able-bodied looking like the anchor | **amputees (S11/S12) inverting the pattern (EMG mattering more) — the single most consequential possible outcome of the campaign** |
| V5 encoding | 74 Hz arm ~−0.08 vs multi-rate; resample arm ≈ equal accuracy at ~1.7× energy | deltas −0.02…−0.15; energy order downsample < multi-rate < resample | 74 Hz arm *matching* multi-rate cross-session (rehabilitates the old C1 answer) |
| V6 training data | none — genuinely untested | anything from ≈strict-level (~0.2–0.4) to near the subject's own SNN | LOSO **beating** the subject's own SNN — report loudly either way; this claim is the bet |
| energy absolutes | SNN ~1.0–1.5 M SynOps ≈ 900–1,500 nJ/prediction; CNN ×0.06 ≈ 1,756 nJ; ×0.5 ≈ 15,000–25,000 nJ | same orders of magnitude | anything off by >10× (suspect a unit/plumbing bug — that IS worth investigating, as plumbing) |

Remember rule 3: every one of these energy numbers is **estimated from
published per-operation constants — not measured on hardware** — and must be
labelled that way anywhere it is quoted.

## 7. Auditing the numbers

Run after `collect`, before anything is reported anywhere:

1. **Mismatch and corruption guards are green.** The collect cell must end
   with exit status 0. Status 1 means either files scored under different
   split protocols got mixed (affected rows withheld automatically) or
   non-finite values were dropped from the aggregation (a result file upstream
   is corrupt). Check both:
   `!python -c "import json; s=json.load(open('results/uni/summary.json')); print(s['mismatches'], s['non_finite_dropped'])"`
   → must print `[] 0`.
2. **n is what actually ran.** Every row of the printed factor table carries
   `n=`. For the full campaign: able-bodied n=10, amputee n=2, and
   `seeds_per_subject` all 3. Smaller n is fine *only* for stages that are
   knowingly partial — say so wherever the number is used.
3. **Spot-recompute one aggregate by hand** (summary vs raw files):
   ```python
   import json, statistics
   vals = []
   for seed in (20260801, 20260802, 20260803):
       p = json.load(open(f"results/uni/protocol_s3.seed{seed}.io.json"))
       vals.append(p["protocols"]["calibrated"]["snn"]["median_per_dof"])
   print("subject 3 seed-mean:", statistics.mean(vals))
   # must equal summary.json -> factors.protocol.variants.io.rows.snn
   #   .calibrated -- subject 3's contribution (and appear in the group mean)
   ```
4. **Amputees are separate.** In `summary.json`, subjects 11 and 12 appear
   only under `"amputee"` group entries, never inside an `"able-bodied"`
   subject list.
5. **Energy is labelled.** `summary.json → rules.energy` says
   `"estimated, not hardware-measured"`; keep that phrase attached to every
   energy number that leaves this repo.
6. **Environment snapshots exist.** Each session wrote a
   `results/logs/uni/colab_env_*.txt` (pip freeze, cores, RAM). Confirm each
   one shows `torch==2.13.0+cpu`, `numpy==2.4.6`, `scipy==1.17.1` — and that
   `results/uni/ENVIRONMENT_DEVIATIONS.md` does not exist (or, if it does,
   that Hani has seen it).
7. **Nothing was averaged by hand.** Any number that gets reported must be
   readable off `summary.json` or the factor-table printout. If you need a
   number that is not there, ask — do not compute new aggregates ad hoc.

## 8. Charts: how they are made, and how they are audited

**`scripts/11_figures.py` is the only way charts are produced.** It draws the
five pre-registered figures from `summary.json` and nothing else — the figure
designs were committed *before* the campaign ran, so they cannot chase the
numbers. The collect stage runs it automatically; re-run any time with:

```bash
python scripts/11_figures.py --summary results/uni/summary.json
```

Outputs in `results/uni/figures/`: `fig1_protocol.png` … `fig5_training_data.png`
plus `figures_manifest.json`.

Audit checklist for any chart before it is shown to anyone:

- **Regenerate it.** Delete nothing; just run the command above and confirm
  the PNGs are reproduced. A chart that cannot be regenerated from
  `summary.json` is not evidence and must not be used.
- **Check the hash chain.** `figures_manifest.json → summary_sha256` must
  equal the current summary's hash
  (`!sha256sum results/uni/summary.json`), and every PNG's footer carries the
  same first-12 hex characters. Mismatch = the chart is stale — regenerate.
- **Check the labels.** Every energy axis must say *estimated / not
  hardware-measured*; every panel must show n or per-subject identity;
  amputees must be visually separate (their own panel, colour, or rows).
- **Never edit a figure by hand** (no cropping numbers off, no annotation of
  conclusions the table doesn't contain). Need a different figure? It gets
  added to `scripts/11_figures.py` and committed first — that keeps every
  published pixel traceable to `summary.json`.

## 9. Reporting anomalies and outliers

Keep a running `results/uni/ANOMALIES.md` (it syncs to Drive with everything
else). One entry per event, using this template:

```markdown
## 2026-09-10, stage baseline, subject 7, seed 20260802
- what happened: SNN job crashed at epoch 41 / R2 came out -0.85 / session died
- evidence: results/logs/uni/s7_snn_20260802.log (last 30 lines pasted below)
- classification: plumbing (crash/OOM/disconnect) | finding (a number)
- action: plumbing -> fixed X and re-ran (say what X was); finding -> none, left as-is
```

The dividing line, spelled out once more:

- **Plumbing** (a job *failed to produce a number*: crash, out-of-memory, disk
  full, disconnect, corrupt download): fix the environment, delete only that
  job's *incomplete/absent* output, re-run the stage (it retries just the
  missing piece), and record it.
- **Findings** (a job *produced a number* you did not expect, however wild):
  the number stays. It gets an ANOMALIES.md entry, it appears in the report,
  and nobody re-runs anything because of it. Re-running until a number looks
  right is the exact failure mode the pre-registration exists to prevent.

## 10. Troubleshooting / edge cases

| symptom | what it means / what to do |
|---|---|
| session disconnected or VM recycled | Normal. New session → cells 1–4 → re-run the same stage cell. Lost work ≤ ~10 min. |
| `FATAL: /content/drive/MyDrive does not exist` | Drive isn't mounted — run cell 1, approve the popup. |
| Drive mount popup fails / loops | `Runtime → Disconnect and delete runtime`, reconnect, try cell 1 again. |
| dry-run prints `CORES 2` / `JOBS 1` | Wrong runtime type. `Runtime → Change runtime type → CPU + High-RAM`, reconnect, rerun cells 1–4. |
| setup: a pinned version fails to install | STOP. Header of `scripts/colab_setup.sh` has the protocol: record in `results/uni/ENVIRONMENT_DEVIATIONS.md`, tell Hani **before** running. |
| setup: test suite red | Do not run anything. Copy the pytest output to Hani. |
| "session crashed after using all available RAM" | Resume, and lower parallelism for that stage: `!SIE_JOBS=3 bash scripts/run_colab.sh --stage <X>`. Most likely on `pretrain` (its cell already starts at 3). |
| disk full during `data` | Raw files normally auto-delete after caching. If it still fills, run `data` in batches: `!SIE_SUBJECTS="1 2 3" bash scripts/run_colab.sh --stage data`, then the next batch (allowed — see §4). |
| NinaPro download slow or failing | The server (`ninapro.hevs.ch`) supports resume — re-running continues partial files. If it is down, do another stage first and retry later. |
| Drive quota exceeded | Syncs start failing (watch `sync_log.txt` gaps). Free ~10 GB or move `SIE_DRIVE_DIR` to an account with space (coordinate with Hani first). |
| `git clone` asks for credentials | Repo is private. Create a fine-grained GitHub token (repo read), store it via Colab's key icon (Secrets) as `GH_TOKEN`, then clone with `https://<token>@github.com/AitchEm-bot/snn_imu_emg.git`. Never paste the token into a cell that gets saved. |
| a training log shows `train loss nan` (the run now stops itself at the first such epoch) | A data defect or a broken restored state. Run `!python scripts/12_diagnose_subject.py --subjects <N>`, save its output, add an `ANOMALIES.md` entry, tell Hani. Never delete anything before the diagnosis has been recorded. |
| subject 5 specifically (the 2026-09 incident) | Known and handled: its shipped .mat ends with one all-NaN glove sample (see `ANOMALIES.md`), covered by the non-finite data rule (`VALIDATION.md` rule 12). Recovery after `git pull`: delete `results/uni/s5/`, `results/uni/energy_s5.seed*.json`, `results/uni/summary.json` and `data/interim/S5_A*_native.npz`, then re-run the stages in order — only the missing S5 pieces re-run. |
| collect ends with exit status 1 | Protocol mismatch or non-finite values dropped — some result file was produced under different settings or is corrupt (usually a stray file from an aborted or pre-fix run). Do **not** delete anything; send Hani the `mismatches` list and `non_finite_dropped` count from `summary.json`. |
| a cell shows no new output for hours | Jobs are hours long; output only appears as jobs start/finish. Check liveness in the left file browser: `results/logs/uni/*.log` timestamps should be recent. |
| approaching the 24 h session cap | Let it die (safe), or `Runtime → Interrupt` ~15 min early for a clean `== final sync`. |
| compute units exhausted mid-campaign | Sessions shorten/downgrade. Wait for the monthly reset, buy pay-as-you-go units, or coordinate a second account with Hani (one session at a time still applies). |
| a number looks impossible (R² < −1, ratio 50×) | First rule out plumbing by reading that job's log (a crash mid-write can leave garbage). If the job completed cleanly: it's a finding — §9. |

## 11. Handing the results back

When the campaign (or your part of it) is done:

1. Run `collect`, the audit checklist (§7), and the chart checklist (§8).
2. Verify the Drive folder holds: all `protocol_*.json`, `energy_*.json`, the
   `s*/`, `c1/`, `pretrain_hold*/` trees, `summary.json`, `figures/`,
   `results/logs/uni/` (including every `colab_env_*.txt`), `ANOMALIES.md`
   (even if it only says "nothing to report"), and `sync_log.txt`.
3. Share the Drive folder with Hani, or commit from the repo checkout:
   **JSONs, figures, logs and ANOMALIES.md — never the model weights**
   (`*.pt` and `models/` are gitignored on purpose).
4. The verdicts themselves get written into `RESULTS.md` §B and the claim
   table of `VALIDATION.md` §5 — that step is done together, not solo.

---

*Session limits and runtime specs are Google's and change without notice —
verified 2026-09 against the [Colab FAQ](https://research.google.com/colaboratory/faq.html).
The dry-run cell prints the truth for the VM you actually got; trust it over
this document.*
