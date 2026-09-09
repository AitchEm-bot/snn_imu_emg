# Final validation — settling the claims at n = 12

This is the pre-registration for the last measurement campaign: the university
run that either confirms or overturns, at twelve subjects, what two weeks of
n = 1 work found. **Everything decision-relevant here is written down before the
run starts, so that no rule can drift to fit a number afterwards.** That
discipline is why the current 1.8× survived scrutiny when the original 5.7× did
not.

One framing note, stated plainly because the temptation runs both ways: the
evidence so far points to *"the SNN is not the right tool for this task."* This
campaign is **not** designed to prove that. It is designed so that either
outcome — SNN unusable, or SNN rehabilitated — would be believed by a hostile
reviewer. A test that can only confirm what we already think is not a test
(compare `scripts/07`'s docstring, which said the same about C1).

---

## 0. The research question

> **Which design factors govern the accuracy and estimated energy cost of
> EMG+IMU finger-kinematics regression when it must generalise across sessions
> — and does a spiking architecture change the trade-off between them?**

It is phrased so that every experiment already run is an instance of "vary one
factor, read accuracy and energy", and so that any outcome answers it. The run
(`scripts/run_uni.sh`) varies one factor per stage; the aggregator
(`scripts/10_aggregate_subjects.py`) prints the factor table.

| factor | experiments it houses (`EXPERIMENTS.md`) | claim | n = 1 answer so far | stage |
|---|---|---|---|---|
| **evaluation protocol & calibration** | 5, 6, 7, 12 (median vs mean, glove-less variant) | V1 | the largest effect of all: ~0.7 R² within→cross; input-only calibration recovers most of the *median* | `baseline` |
| **architecture: spiking vs conventional** | 2, 9, 11, 12b, 14 | V2 V3 | ≈1.8× cheaper at matched median accuracy; 0.12 below the CNN's ceiling | `energy` |
| **temporal encoding / clock** | 1, 14 | V5 | tuning buys energy, not accuracy; 74 Hz costs ~0.08 cross-session | `c1` |
| **sensor set** | 10, 13 | V4 | the IMU carries the signal (EMG adds ~0.02); 8 IMUs ≈ 16; amputees unknown | `modality` |
| **training data** | 8; cross-subject untested | V6 | optimum 8,000 windows; other people's data untested | `pretrain` |

The words doing the abstraction, so nobody tightens them later: *design
factors* is an open list; *estimated* honours rule 8 below; *a spiking
architecture* is not "multi-rate f4@1111", whichever configuration wins is the
instance; *change the trade-off* is direction-free; *must generalise across
sessions* is the one commitment, and it is the finding that survived. No
"CNN" — the comparator is *conventional*, which is why the ridge baseline (11)
fits and a future TCN would too.

What it deliberately cannot claim: that spiking networks *enable* prosthetics.
Nothing measured supports that.

---

## 1. The claims going in, and what would settle each

Current status is n = 1 (subject 1), mostly 1–3 seeds. Verdicts below are what
the campaign must confirm or refute. **Metrics and gates are fixed in §2 and do
not move.**

| # | factor | claim / finding | going in (n=1) | settled by |
|---|---|---|---|---|
| **V1** | protocol | within-session evaluation overstates cross-session by ~0.7 R²; input-side calibration recovers most of the *median* | measured on 2 architectures | same measurement on 12 subjects: mean ± SD across subjects of the three protocol levels, both architectures |
| **V2** | architecture | C2: tuned SNN uses **≈1.8×** less estimated energy at matched median accuracy | matched pair inside the gate, but CNN side 1 seed | 3 seeds **both** sides, per subject; matched pairs re-found per subject under the §2 rule; report the across-subject distribution of ratios |
| **V3** | architecture | accuracy ceiling: no SNN configuration reaches the CNN's best accuracy | ceiling ~0.65 vs 0.77 | if any V2-config SNN reaches within 0.02 of the CNN's per-subject best median, the ceiling claim is dead |
| **V4** | sensors | EMG adds only ~0.02 R² given the IMU; 8 IMUs ≈ 16 | CNN, subject 1 | modality + sensor-count ablation per subject, scored cross-session; **amputees (S11, S12) reported separately and never pooled** — the finding inverting for them is the single most consequential possible outcome |
| **V5** | encoding | C1 (revisit): the fast clock *does* matter cross-session (74 Hz costs ~0.08), contradicting the within-session ablation | one sweep's side-effect | the original 3-arm C1 ablation re-run under the cross-session calibrated protocol, 3 seeds, on 4 subjects |
| **V6** | training data | accuracy is the binding constraint; cross-subject data is the largest untried lever | untested | leave-one-subject-out SNN scored zero-shot on the held-out person vs that person's own per-subject SNN |

**The "SNN cannot be used" conclusion is the conjunction of V2 being ≤~2×, V3
holding, and V6 failing to close the gap** — cheaper-but-capped-and-mediocre. If
V3 falls or V5 rehabilitates C1's mechanism, the conclusion softens and must be
reported as such.

## 2. Pre-registered rules (frozen — the same ones already declared in `scripts/13_c2_rematch.py`)

1. **Accuracy metric: median per-DOF R².** The mean is dominated by degenerate
   joints whose *label* offset moves between sessions (A.11). The mean is still
   reported, never headlined.
2. **Headline protocol: cross-session, calibrated, INPUTS ONLY**
   (`--no-calibrate-targets`) — what a glove-less device can do. Strict and
   calibrated-both are reported alongside, for every model.
3. **Fairness gate: |Δ median| ≤ 0.02** between models before any energy ratio
   is quoted. No pair inside the gate → bracket only, clearly labelled.
4. **Splits:** test = whole held-out acquisition A3; calibration = A3 rep 1,
   scored on rep 2; val = reps 9–10 of A1+A2. Per-subject normalisation for any
   multi-subject model (`configs/data_multisubject.yaml`, generated; a test
   fails if it drifts from `data.yaml` in any other line).
5. **Seeds:** 3 per (model, config, subject) for anything a verdict rests on.
   20260801–03. Seeds are averaged within a subject first; SD is across
   subjects.
6. **Budgets:** 8,000 train / 500 val / whole-test (A.4's measured optimum).
   SNN config: **f4 @ 1111 Hz** (`configs/encoders_f4.yaml`, A.15).
7. **Amputees (S11, S12) are always broken out, never pooled** with able-bodied.
8. **Every energy/latency figure is labelled "estimated, not hardware-measured."**
   SNN SynOps are counted over the held-out session under the calibrated
   inputs; CNN MACs are architecture-only; both costed with the 45 nm constants
   in `configs/energy.yaml`.
9. **Negative or messy results are reported as-is** — including partially
   finished stages if the slot ends early (the aggregator refuses to average
   across mismatched protocols and prints n everywhere).
10. **V6 protocol (declared here, since it had never been specified):** the
    leave-one-subject-out SNN is trained on the other eleven subjects and scored
    **zero-shot** on the held-out subject's A3 rep 2, calibrated on rep 1 like
    every other model. Encoder thresholds are re-fitted on the held-out
    subject's A1+A2 *inputs* (labels unused), as every `scripts/09` re-score
    does; targets are z-scored with that subject's own A1+A2 statistics, the
    same footing as the per-subject baseline it is compared with. Fine-tuning
    on the held-out subject is **not** part of this campaign; if it is added
    later it is a separate row, not a revision of this one.
11. **The within-session column of V1** comes from the best validation R²
    recorded at training time (same sessions as training, mean over active
    DOFs, selected by early stopping). It is slightly optimistic and is used only
    for the ~0.7 contrast, never for matching.
12. **Non-finite data rule** *(amended 2026-09-09, forced by a crash, not by a
    number: subject 5's shipped .mat ends with one all-NaN glove sample, which
    silently poisoned every model weight and 30+ h of compute before any score
    existed).* A window touching a non-finite sample — in any input modality
    or in the target sample it uses — is **dropped and counted**, identically
    for every subject and both architectures; counts are logged per recording
    and never imputed. If a subject loses **more than 5 % of its test windows**
    to this rule, the subject is excluded and reported as excluded. For
    subject 5 the rule drops ~6 of ~89,000 windows (0.007 %), all at the tail
    of A1; its test session is untouched. Non-finite values that reach any
    later stage anyway are a hard error (normaliser, trainer) or are dropped,
    counted and fail the aggregation (`scripts/10`, exit 1).
13. **Metric edge for undefined DOFs** *(amended 2026-09-09, same occasion,
    before any subject exhibits it):* per-DOF R² is NaN by design for a DOF
    with zero variance in the scored slice; the **median is taken over the
    defined DOFs** and `n_undefined_dofs` is recorded alongside. Identical to
    the plain median whenever all 18 DOFs are defined — true for every subject
    scored before this amendment.

## 3. The run

`./scripts/run_uni.sh` is the vehicle — natively or as `docker compose up -d`
(see `RUNBOOK.md`), or wrapped for Google Colab by `scripts/run_colab.sh`
(see `COLAB.md`; Drive-backed persistence, same stages, same rules — the
university machine fell through, so Colab is the currently planned vehicle).
One stage per factor, ~16 cores assumed (Colab's ~8 roughly doubles the wall
clock; `COLAB.md` §5 has the re-costed table):

| stage | factor | claims | ~h |
|---|---|---|---|
| 1 `data` — download + decimate 12 subjects | — | all | 5 |
| 2 `baseline` — SNN (f4@1111, 3 seeds) + CNN (widths incl. 0.10–0.15 gap, 3 seeds) per subject, scored at all three protocol levels in both variants | protocol | V1 (+ models for V2 V3) | 16 |
| 3 `energy` — SynOps over the calibrated held-out session + CNN MACs, per subject × seed | architecture | V2 V3 | <1 |
| 4 `modality` — EMG-only / IMU-only / 8-IMU CNN per subject, scored cross-session | sensors | V4 | 5 |
| 5 `c1` — 3-arm rate ablation, cross-session calibrated, 3 seeds × 4 subjects (S1, S2, S11, S12), inputs-only re-score | encoding | V5 | 8 |
| 6 `pretrain` — leave-one-subject-out, scored on the held-out subject | training data | V6 | 10 |
| 7 `collect` — the factor table; refuses mismatches | all | all | <1 |
| **total** | | | **~46 — needs the 96 h slot or two 48 h slots** |

**Priority order if time runs out = stage order.** Stages 1–4 alone settle
V1–V4, which is a complete paper.

## 4. Prep checklist

- [x] `run_uni.sh`: 3-seed loop, gap widths ×0.10/×0.125/×0.15, f4 encoder
      wiring, both scoring variants for every model, one stage per factor
      (`energy`, cross-session scoring of the sensor arms and the C1 arms,
      held-out-subject scoring of the LOSO models)
- [x] `scripts/10` produces the factor table under the §2 rules (tested on a
      synthetic results tree, `tests/test_aggregate_factors.py`)
- [x] `configs/data_multisubject.yaml` — stage 6 no longer needs a file edit
- [x] `h5py requests ptflops` installed in the dev venv
- [x] Docker image builds, runs the suite inside, and `run_uni.sh` is its
      entrypoint (`Dockerfile`, `docker-compose.yml`)
- [x] Colab path: `scripts/run_colab.sh` (Drive restore + periodic sync +
      environment snapshots), `scripts/colab_setup.sh` (pinned installs + suite),
      `notebooks/colab_campaign.ipynb`, and `COLAB.md` for the researcher
      running it; `scripts/11_figures.py` draws the pre-registered figures from
      `summary.json` (collect stage runs it; tested on the synthetic tree)
- [ ] on the machine that runs it — Colab: run notebook cells 1–4 and confirm
      the dry-run prints ~8 cores (COLAB.md §3); a dedicated box: `docker
      compose build && docker compose run --rm sie --dry-run` (RUNBOOK.md)
- [ ] dedicated box only: disable sleep (`powercfg /change standby-timeout-ac 0`
      on Windows; cost two days on the laptop); Docker Desktop: give the VM all
      cores/RAM or `SIE_JOBS` follows an under-reported `nproc`
- [ ] confirm core count → `SIE_JOBS`; more cores = more parallel runs, never a
      faster single run; a GPU buys nothing (measured)

## 5. Reporting commitments

Results overwrite `RESULTS.md` §A as §B with per-subject provenance under
`results/uni/`. The claim table (§7) gets its final verdicts with n = 12
attached, organised by the factor table of §0. If the campaign kills a finding
this document calls likely, it is reported with the same prominence the finding
had. The four standing honesty rules apply unchanged (`DIRECTIONS.md` §9).
