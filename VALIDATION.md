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

## 1. The claims going in, and what would settle each

Current status is n = 1 (subject 1), mostly 1–3 seeds. Verdicts below are what
the campaign must confirm or refute. **Metrics and gates are fixed in §2 and do
not move.**

| # | claim / finding | going in (n=1) | settled by |
|---|---|---|---|
| **V1** | Protocol: within-session evaluation overstates cross-session by ~0.7 R²; input-side calibration recovers most of the *median* | measured on 2 architectures | same measurement on 12 subjects: report mean ± SD across subjects of the three protocol levels |
| **V2** | C2: tuned SNN uses **≈1.8×** less estimated energy at matched median accuracy | matched pair inside the gate, but CNN side 1 seed | 3 seeds **both** sides, per subject; matched pairs re-found per subject under the §2 rule; report the across-subject distribution of ratios |
| **V3** | Accuracy ceiling: no SNN configuration reaches the CNN's best accuracy | ceiling ~0.65 vs 0.77 | if any V2-config SNN reaches within 0.02 of the CNN's per-subject best median, the ceiling claim is dead |
| **V4** | Sensors: EMG adds only ~0.02 R² given the IMU; 8 IMUs ≈ 16 | CNN, subject 1 | modality + sensor-count ablation per subject; **amputees (S11, S12) reported separately and never pooled** — the finding inverting for them is the single most consequential possible outcome |
| **V5** | C1 (revisit): the fast clock *does* matter cross-session (74 Hz costs ~0.08), contradicting the within-session ablation | one sweep's side-effect | the original 3-arm C1 ablation re-run under the cross-session calibrated protocol, 3 seeds, on ≥4 subjects |
| **V6** | Accuracy is the binding constraint; cross-subject pretraining is the largest untried lever | untested | leave-one-subject-out pretraining vs per-subject baselines |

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
   calibrated-both are reported alongside.
3. **Fairness gate: |Δ median| ≤ 0.02** between models before any energy ratio
   is quoted. No pair inside the gate → bracket only, clearly labelled.
4. **Splits:** test = whole held-out acquisition A3; calibration = A3 rep 1,
   scored on rep 2; val = reps 9–10 of A1+A2. Per-subject normalisation for any
   multi-subject model (`normalisation.per_subject: true`).
5. **Seeds:** 3 per (model, config, subject) for anything a verdict rests on.
   20260801–03.
6. **Budgets:** 8,000 train / 500 val / whole-test (A.4's measured optimum).
   SNN config: **f4 @ 1111 Hz** (`configs/encoders_f4.yaml`, A.15).
7. **Amputees (S11, S12) are always broken out, never pooled** with able-bodied.
8. **Every energy/latency figure is labelled "estimated, not hardware-measured."**
9. **Negative or messy results are reported as-is** — including partially
   finished stages if the slot ends early (the aggregator refuses to average
   across mismatched protocols and prints n everywhere).

## 3. The run

`./scripts/run_uni.sh` is the vehicle (see `RUNBOOK.md` for operation). Stage
map to the claims, ~16 cores assumed:

| stage | claims | ~h |
|---|---|---|
| 1 `data` — download + decimate 12 subjects | — | 5 |
| 2 `baseline` — SNN (f4@1111, 3 seeds) + CNN (widths incl. 0.10–0.15 gap, 3 seeds) per subject, both protocols | V1 V2 V3 | 16 |
| 3 `modality` — EMG-only / IMU-only / 8-IMU per subject (CNN) | V4 | 5 |
| 4 `c1_controls` — 3-arm rate ablation, cross-session calibrated, 3 seeds × 4 subjects (S1, S2, S11, S12) | V5 | 8 |
| 5 `pretrain` — leave-one-subject-out | V6 | 10 |
| 6 `collect` — aggregate, refuse mismatches | all | <1 |
| **total** | | **~45 — needs the 96 h slot or two 48 h slots** |

**Priority order if time runs out = stage order.** Stages 1–3 alone settle
V1–V4, which is a complete paper.

## 4. Prep checklist — all on the laptop, before booking

- [ ] `pip install h5py requests ptflops` — **missing from the current venv**;
      stage 1 dies without the first two
- [ ] `configs/encoders_f4.yaml` exists ✔ (this commit) — stage 2 must pass it
      via `--encoder-config`
- [ ] `run_uni.sh`: add 3-seed loop to stage 2, the ×0.10/×0.125/×0.15 CNN
      widths, stage `c1_controls`, and `--encoder-config` wiring **(not yet
      done — the script still runs 1 seed, default encoders)**
- [ ] set `normalisation.per_subject: true` before stage 5 (`RUNBOOK.md`)
- [ ] `./scripts/run_uni.sh --dry-run` passes on the target machine
- [ ] `pytest tests/ -q` — 78 — passes on the target machine (preflight enforces)
- [ ] uni box: disable sleep (`powercfg /change standby-timeout-ac 0` on
      Windows); this cost two days on the laptop
- [ ] confirm core count → set `SIE_JOBS`; more cores = more parallel runs,
      never a faster single run; a GPU buys nothing (measured)

## 5. Reporting commitments

Results overwrite `RESULTS.md` §A as §B with per-subject provenance under
`results/uni/`. The claim table (§7) gets its final verdicts with n = 12
attached. If the campaign kills a finding this document calls likely, it is
reported with the same prominence the finding had. The four standing honesty
rules apply unchanged (`DIRECTIONS.md` §9).
