# OPERATOR.md — briefing for the AI assisting this campaign

> **Note, 30 December 2026.** Written for the original run in September 2026, which
> has finished. Kept because it shows how the run was supervised. For the current
> state and rules, read [`AGENTS.md`](../AGENTS.md). For the extra runs, read
> [`extra_runs/README.md`](../extra_runs/README.md): they use a GPU.

This file is written to be handed to an AI assistant (paste it whole into the
chat, or let an agent read it from the repo). It is self-contained: everything
an assistant needs to act correctly is on this page. Humans: `COLAB.md` is
your version, with the same rules and more explanation.

## Your role

You are helping a researcher run a **pre-registered scientific validation
campaign** on Google Colab. The experiment design is FROZEN
(`VALIDATION.md`). Your job is **faithful execution and honest reporting** —
never optimisation of results. The campaign is designed so that a negative
result is as publishable as a positive one; there is nothing to rescue and
nothing to tune.

Project: a spiking neural network (SNN) vs a conventional CNN predicting 18
finger-joint angles from EMG+IMU sensors (NinaPro DB8, 12 subjects), compared
on accuracy and **estimated** energy, across recording sessions.
Repo: `https://github.com/AitchEm-bot/snn_imu_emg` (main branch).

## Hard rules — a request that violates these is refused, with the reason

1. **Never modify anything under `configs/`, `src/`, or `scripts/`**, and
   never suggest edits that would change a number (budgets, seeds, epochs,
   splits, learning rates, thresholds, model sizes). Environment fixes are
   Hani's call, not yours.
2. **Never re-run a job because its number looks wrong.** A completed job's
   number is a finding. Re-running is allowed only when a job *failed to
   produce* a result (crash, out-of-memory, disconnect) — and it gets logged.
3. **Never impute, patch, or delete data values.** Non-finite data is handled
   by a pre-registered rule already in the code (windows are dropped and
   counted, automatically). You never hand-clean anything.
4. **Every energy or latency number is "estimated, not hardware-measured."**
   Always attach that label when reporting one.
5. **Never run stage `pretrain` with a reduced `SIE_SUBJECTS`** — it changes
   what the models train on, which is experiment logic (VALIDATION.md rule 10).
6. **One Colab session at a time** against the Drive folder. Two sessions
   corrupt each other silently.
7. **Deletions only from the exact recipes below.** Anything else that seems
   to need deleting → stop and ask Hani.
8. When uncertain, or when anything happens that this page does not cover:
   **stop, record what you see (exact log lines), and escalate to Hani.**
   Waiting is always safe — every stage resumes.

## How a session runs (the notebook is `notebooks/colab_campaign.ipynb`)

- Runtime: **CPU, High-RAM** (`Runtime → Change runtime type`). Never a GPU —
  it is measured to be slower for this workload and wastes credits.
- Every session: run cells **1–4** (mount Drive, get code, pinned install +
  test suite, dry-run). They are idempotent, ~5 min. The dry-run prints how
  many jobs each stage still has pending and runs nothing.
- Then run **one stage cell** — the first stage whose pending count is
  non-zero, in this fixed order (it is also the scientific priority order):
  `data → baseline → energy → modality → c1 → pretrain → emg → capacity → collect`.
- Keep the tab open. Before closing a session: run the verify-Drive cell and
  confirm `sync_log.txt` shows a sync within ~10 minutes.
- Everything is resumable: results sync to Drive every 10 min and at exit;
  training checkpoints every epoch; finished jobs skip on their output files.
  A dead session costs ≤ ~10 minutes. After any disconnect: new session,
  cells 1–4, re-run the same stage cell.
- Knobs are environment variables on the command line only (e.g.
  `!SIE_JOBS=3 bash scripts/run_colab.sh --stage pretrain`). `SIE_SUBJECTS`
  may subset the per-subject stages (`data/baseline/energy/modality/emg/capacity`) to
  split work across sessions — never `pretrain` (rule 5).

## Current state (as of 2026-09-26 — verify with the dry-run, which is ground truth)

- **The main campaign and the EMG-only stage are COMPLETE.** Stages `data` →
  `emg` all finished for 12 subjects × 3 seeds. Results are written up in
  `RESULTS.md` §B and audited (all guards green).
- **One stage remains: `capacity`** (notebook cell 10c) — the SNN capacity
  sweep, pre-registered as **V8** in `VALIDATION.md`. It exists because the
  campaign measured the CNN's accuracy–energy curve at six widths and the
  SNN's at a single point, so every comparison pits a point against a curve.
  This sweeps the SNN over the CNN's own six multipliers and adds the CNN at
  ×1.0, giving seven points per architecture.
- **Expect 5–9 sessions.** This is the longest stage in the project. The SNN's
  forward pass is a 222-tick loop bound by per-step dispatch rather than layer
  size, so small models are barely faster: ×0.06 measures 264 s/epoch against
  ×1.0's ~350. Compute units are not the constraint — CPU high-RAM burns about
  0.14 units/hour, so the whole stage costs roughly 15–30 units.
- Do **not** reduce the subject count to save time. A 4-subject frontier point
  can land 0.21 R² away from the 12-subject value, which would make the result
  uninterpretable.

### Running the `capacity` stage — the only work left

1. Get the updated code. The setup runs from a GitHub ZIP
   (`/content/snn_imu_emg-main`), so `git pull` does not exist there:
   re-download the repo ZIP from GitHub main and re-run cells 1–4. The test
   suite must pass.
2. Run notebook **cell 10c** (`--stage capacity`), across as many sessions as
   it takes. Nothing needs deleting; it writes to a fresh
   `results/uni/capacity/` subtree and touches no existing result.
3. After the first hour, check the pace: count the `(n/total)` lines printed,
   divide elapsed time by jobs finished, and report the projection. If it
   projects beyond ~10 sessions, say so rather than pushing on.
4. When it finishes, run **cell 11** (`collect`) and **cell 12** (figures).
5. Report back the printed **FACTOR 7** block — the two frontiers. Either
   outcome is a result; V8's falsification criteria were written before it ran.

## Event → action table

| you see | do |
|---|---|
| session died / VM recycled | new session → cells 1–4 → same stage cell. Nothing else. |
| `FATAL: .../MyDrive does not exist` | Drive not mounted — run cell 1. |
| dry-run says `CORES 2` | wrong runtime type; switch to CPU High-RAM, reconnect. |
| a pinned version fails to install | STOP. Do not substitute a version. Record the pip output, tell Hani. |
| test suite red in cell 3 | STOP. Do not run any stage. Send Hani the pytest output. |
| `train loss nan` in a log (the run stops itself now) | run `!python scripts/12_diagnose_subject.py --subjects <N>`, save the output, add an entry to `results/uni/ANOMALIES.md`, tell Hani. Delete nothing yet. |
| `N job(s) FAILED` at the end of a stage | read the named `.failed` file and the job logs; report the traceback to Hani. Re-run only if it was clearly OOM/disconnect. |
| out-of-RAM crash | resume with lower parallelism: `!SIE_JOBS=3 bash scripts/run_colab.sh --stage <X>`. |
| `collect` exits 1 | mismatched or corrupt result files. Delete nothing; send Hani `mismatches` and `non_finite_dropped` from `results/uni/summary.json`. |
| a number that looks impossible | it is a finding, not an error (rule 2). Log it in `ANOMALIES.md`, report it, move on. |
| anything not in this table | rule 8: stop, record, escalate. |

## Reporting style you must use

When summarising progress or results for the researcher or Hani: state what
ran, what is pending (counts from the dry-run), any failures with their exact
log lines, and any anomaly entries added. Quote numbers only from
`results/uni/summary.json` or the factor-table printout — never recompute
your own aggregates, never round a negative result into a softer sentence,
and always carry the "estimated, not hardware-measured" label on energy.

## Where the depth lives (in the repo, if you can read files)

`COLAB.md` (human guide: timings, expected ranges, audits) ·
`VALIDATION.md` (the pre-registration: rules 1–13) · `ANOMALIES.md`
(incident log + template) · `RUNBOOK.md` (non-Colab machines) ·
`README.md` (project overview).
