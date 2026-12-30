# Final validation — settling the claims at n = 12

> **Note, 30 December 2026.** This is the dated plan with its verdicts. Corrections
> are listed at the end. For current figures use the [README](../README.md).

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

| factor | experiments it houses (`EXPERIMENTS.md`) | claim | n = 1 answer | **n = 12 answer (`RESULTS.md` §B)** | stage |
|---|---|---|---|---|---|
| **evaluation protocol & calibration** | 5, 6, 7, 12 (median vs mean, glove-less variant) | V1 | the largest effect of all: ~0.7 R² within→cross | **confirmed at ~0.50–0.64; the SNN's real edge is holding 0.328 under strict where every CNN collapses** | `baseline` |
| **architecture: spiking vs conventional** | 2, 9, 11, 12b, 14 | V2 V3 | ≈1.8× cheaper; 0.12 below the CNN's ceiling | **6.51× median (floor 1.68×); ceiling claim dead — SNN reaches the best CNN in 3/12** | `energy` |
| **temporal encoding / clock** | 1, 14 | V5 | tuning buys energy, not accuracy; 74 Hz costs ~0.08 | **multi-rate wins cross-session: +0.159 over 74 Hz, +0.106 over resampled (n = 2 able-bodied)** | `c1` |
| **sensor set** | 10, 13 | V4 | the IMU carries the signal (EMG adds ~0.02) | **refuted and inverted: EMG-only ≥ full everywhere; for amputees EMG-only is worth +0.63** | `modality` |
| **training data** | 8; cross-subject untested | V6 | optimum 8,000 windows; other people's data untested | **cross-subject fails: LOSO zero-shot −0.41 R², negative in all 12** | `pretrain` |
| **architecture × sensor set** | 10, 16 | V7 | *(opened by V4)* untested | **the energy edge is input-dependent: 3.37× on EMG-only vs 6.51× full, reversing in 2/10; but EMG-only is the only SNN config with positive amputee accuracy** | `emg` |
| **capacity** | 14, 16 | V8 | *(opened by B.2)* one SNN point vs six CNN widths | **the SNN peaks at ×0.25, not ×1.0, in all ten able-bodied subjects; matched ratios become 56–164× and the ceiling closes to 0.0118** | `capacity` |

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

**SETTLED 2026-09-20 at n = 12.** The campaign ran to completion (~270 h,
12 subjects × 3 seeds, every guard green); full evidence in `RESULTS.md` §B.
The "going in" column is the n = 1 status this document was written with; the
verdict column is what the campaign returned under the §2 rules, which did not
move.

| # | factor | claim going in (n = 1) | **verdict at n = 12** |
|---|---|---|---|
| **V1** | protocol | within-session overstates cross-session by ~0.7 R²; input-side calibration recovers most of the median | **CONFIRMED, smaller and asymmetric.** Drop is ~0.50 (SNN) / ~0.64 (CNN ×0.06). New: under strict the SNN holds 0.328 while every CNN collapses (best 0.241) — the SNN's edge is session robustness, not accuracy (B.1) |
| **V2** | architecture | tuned SNN uses **≈1.8×** less estimated energy at matched median accuracy | **CONFIRMED and larger: median 6.51×** (range 1.68–20.43×, 8/10 able-bodied matched). The n = 1 figure was depressed by a single-seed CNN. Point estimate is tie-break-sensitive (3.66–6.62×); the robust floor is **1.68× in every able-bodied subject** (B.2). **Qualified by V7** (input-dependent, 3.37× on EMG-only) and **superseded by V8**: 56–164× once both architectures are swept over capacity |
| **V3** | architecture | no SNN configuration reaches the CNN's best accuracy | **DEAD by its own criterion.** SNN within 0.02 of the best CNN in 3 of 12 subjects, beating it outright in 2 (S3, S8). Mean ceiling gap still +0.072 ± 0.069 at the nominal point (B.3). **Superseded by V8:** with both architectures swept, the gap is 0.0118 — inside the gate, i.e. gone at the group level |
| **V4** | sensors | EMG adds only ~0.02 R² given the IMU; 8 IMUs ≈ 16 | **REFUTED, and inverted for amputees.** EMG-only beats the full sensor set for able-bodied at every width; 8 IMUs are worse, not equal. **Amputees: every IMU-bearing model is negative; EMG-only is worth +0.63 R²** — present in both amputees independently (B.4) |
| **V5** | encoding | the fast clock *does* matter cross-session (74 Hz costs ~0.08) | **CONFIRMED (n = 2 able-bodied).** Multi-rate 0.666 vs 74 Hz 0.508 (−0.159) and resampled 0.560 (−0.106), at middling energy — dominated by neither control. Overturns §5's within-session verdict. Weak evidence: two subjects (B.5) |
| **V6** | training data | cross-subject data is the largest untried lever | **REFUTED decisively.** LOSO zero-shot 0.103 vs own 0.517 → **−0.414 ± 0.186**, negative in all twelve subjects (B.6) |
| **V7** | architecture × sensor set | *(added 2026-09-21)* the SNN's energy edge grows on sparse EMG-only input | **H1 REFUTED**: 3.37× vs the full-sensor 6.51×, and it reverses in 2 of 10 subjects (0.52×). The edge was the CNN being penalised by dense multi-rate input, not spiking efficiency. **H2 supported**: EMG-only is the only SNN config with positive amputee accuracy (B.7) |
| **V8** | capacity | *(added 2026-09-26)* the SNN frontier was measured at one point against the CNN's six | **H1/H2/H3 ALL SUPPORTED.** SNN accuracy peaks at ×0.25, not ×1.0 — in all ten able-bodied subjects. Matched ratios become **56–164×** (vs 6.51×) and the ceiling closes to **0.0118**, inside the gate. The campaign had measured the SNN at its worst operating point (B.8) |

### V7 — architecture × sensor set (pre-registered 2026-09-21, **SETTLED 2026-09-22**)

> **VERDICT: H1 REFUTED · H2 SUPPORTED · H3 split as predicted.** Evidence
> `RESULTS.md` §B.7. The falsification criterion below was met exactly as
> written — the EMG-only median matched ratio is **3.37×**, below the
> full-sensor 6.51× — so "sparsity suits spike coding" is reported
> **unsupported**, with no re-matching, no metric change and no subject
> excluded. Two consequences worth carrying into the paper: the floor claim
> that held for every full-sensor subject (≥1.68×) **does not survive** on
> EMG-only inputs (2 of 10 subjects have a *cheaper* matched CNN, 0.52×), and
> the mechanism is that the SNN shed its three rarely-firing IMU branches
> (29/29/14 arrivals) while keeping the EMG branch that fires on all 222 ticks
> — so the CNN saved 6.1× where the SNN saved 1.9×. H2 held: EMG-only is the
> only SNN configuration with positive amputee accuracy (+0.2968 ± 0.086
> against −0.0651 full-sensor), though neither amputee yields a matched pair,
> so no ratio is quoted for them.

The campaign's own V4 result says EMG-only ≥ full sensors, and for amputees it
is the **only** working sensor set — but the sensor ablation was **CNN-only**,
so the configuration that finding implies, an **EMG-only SNN**, has never been
measured at n = 12. This declares that run before it happens.

**Hypotheses, stated before any EMG-only SNN result exists:**

- **H1 (energy).** The SNN's matched-pair energy ratio on EMG-only inputs is
  **larger** than on EMG+IMU inputs, because spike coding suits sparse
  event-like signals and is penalised by dense continuous ones. Prior: A.5
  measured **5.18× on EMG alone against 1.22× with the IMU** at n = 1.
- **H2 (amputees).** EMG-only is the only SNN configuration reaching positive
  cross-session median R² for S11/S12, mirroring the CNN result in B.4.
- **H3 (accuracy).** EMG-only changes SNN accuracy by a subject-dependent
  amount whose sign follows that subject's CNN sensor preference in B.4 — i.e.
  it should *cost* accuracy on IMU-favouring subjects (S1, S6, S7) and gain on
  the rest.

**What would falsify H1, declared now:** if the EMG-only median matched ratio
is **≤** the full-sensor median (6.51×), the "sparsity suits spike coding"
mechanism is **not supported** and is reported as such — no re-matching, no
metric change, no subject exclusion.

**Partial-information disclosure (required for honesty, since this is not a
blind pre-registration):** the EMG-only **CNN** accuracies are already known
from the `modality` stage (able-bodied 0.428 / 0.599 / 0.632 at ×0.06 / ×0.25 /
×0.5, one seed, three widths). The **SNN** side is entirely unknown, and it is
the SNN score that selects the matched pair. This stage re-trains the CNN at
**3 seeds × the full 6 widths**, so the matching is performed on fresh numbers
under rule 5, not on the one-seed modality figures.

**Rules: unchanged.** Median per-DOF, calibrated inputs-only headline, gate
0.02 with the bracket rule, 3 seeds averaged within subject first, amputees
never pooled, energy always labelled estimated. Reporting follows B.2: quote
the **floor** (cheapest CNN that is not less accurate) plus the pre-registered
median and its range — never a lone maximum.

### V8 — capacity frontier, both architectures (pre-registered 2026-09-26, **SETTLED 2026-09-26**)

> **VERDICT: H1 SUPPORTED (more strongly than stated) · H2 SUPPORTED ·
> H3 SUPPORTED.** Evidence `RESULTS.md` §B.8. H1 asked only whether ×0.5 stayed
> within 0.02 of ×1.0; in fact **accuracy peaks at ×0.25 and declines toward
> ×1.0**, so the nominal configuration is the least accurate *and* most
> expensive point on its own frontier, in **all ten** able-bodied subjects
> (gains +0.024 to +0.160). H2 held: the frontiers cross — the SNN dominates
> the low-energy region, the CNN the high-accuracy end. H3 held: the gate stops
> being load-bearing, because dominance is now readable directly.
>
> Two consequences for already-published claims, reported here rather than
> silently folded in. **V2's magnitude**: matched ratios become **56–164×**
> against the published 6.51×, because that figure measured one badly-chosen
> operating point, not the architecture. **V3's ceiling**: adding CNN ×1.0 does
> make it the new best CNN (0.596) exactly as declared possible below, but the
> best SNN (×0.25, 0.584) is **0.0118** behind it — inside the gate. The
> ceiling is therefore gone at the **group** level, not merely in 3 of 12
> subjects. Per the declaration below, §B.2 and §B.3 are left standing as
> measurements of the nominal configuration and are **amended, not
> overwritten**; §B.8 supersedes them for any claim about what the two
> architectures can achieve.

The campaign characterised the CNN's accuracy–energy frontier at **six** widths
and the SNN's at **one**. Every matched pair therefore compares a point to a
curve, and the gate/bracket/tie-break machinery of rule 3 exists only to make
that possible. This declares the run that removes it.

**Design.** The SNN is swept over the CNN's **own six multipliers** — ×0.06,
×0.1, ×0.125, ×0.15, ×0.25, ×0.5 — applied to its nominal hidden widths
(`emg [256,128]`, `acc/gyro [128,64]`, `mag [64,32]`, `fusion [128]`), so both
architectures span the same fractional range of their own design. That also
lands them parameter-matched to within 5 % at ×0.06 (SNN 4,879 vs CNN 4,638)
and within 2× across the range. The **CNN is additionally run at ×1.0**
(343,698 parameters), its designed size, which the campaign never ran. Result:
seven points per architecture. 12 subjects × 3 seeds, all §2 rules unchanged.

**Hypotheses, before any swept SNN result exists:**

- **H1 (downward capacity is free).** SNN accuracy at ×0.5 is within 0.02 of
  ×1.0, so halving capacity improves the energy ratio at no accuracy cost.
  Prior: A.15 found halving the encoder receptive fields cost **no** accuracy
  at two-thirds the energy, i.e. the model does not use the capacity it has.
- **H2 (the frontiers cross).** In the low-energy region the SNN frontier lies
  above the CNN's; at high energy the CNN's lies above. Dominance is regional,
  not global.
- **H3 (the apparatus becomes unnecessary).** With seven points per
  architecture, regional dominance is readable directly from the frontier plot,
  and the 0.02 gate is no longer load-bearing for the energy claim.

**Falsification, declared now:**

- H1 fails if ×0.5 accuracy is **more than 0.02 below** ×1.0 — reported as
  "the campaign configuration is already at its own efficiency frontier",
  which validates rather than overturns the published choice.
- H2 fails if either frontier dominates at **every** energy; that is reported
  as-is and is a cleaner result than a crossing.

**Effect on already-settled claims, declared before the numbers exist.**
V2 and V3 stay **frozen as published** — the capacity arms are reported as
their own factor, not folded back into them. But adding CNN ×1.0 may make it
the new best CNN for some subjects, which would change the V3 ceiling gap. If
so, that recomputation is reported explicitly as an amendment alongside the
original, in both directions, and the original verdict is not quietly
overwritten.

**Partial-information disclosure.** Unlike V7 this is not close to blind: the
CNN's six widths and the SNN's ×1.0 are already measured and published. What
is unknown is every swept SNN point and CNN ×1.0. The known points are reused
rather than re-run, so they cannot be re-rolled.

**Bit-identity gate.** The SNN width multiplier
(`sie.models.snn_model.apply_width_multiplier`) returns the *same config
object* at ×1.0, so the default path executes no new code. This stage may not
run until a ×1.0 training run is verified to reproduce the campaign
bit-identically; a silent change there would invalidate V2 and V3.

**The "SNN cannot be used" conclusion was defined here as the conjunction of
V2 ≤ ~2×, V3 holding, and V6 failing. Two of those three legs broke, so the
conclusion does not stand** — and this document committed to reporting that
with the prominence the original claim had. What stands instead: a spiking
architecture buys a several-fold *estimated* energy advantage at matched
cross-session accuracy and real robustness to session shift; it buys no
accuracy; and the dominant factors are sensor choice and calibration, not
architecture. Nothing ran on neuromorphic silicon, so the prosthetics claim
remains unsupported — and amputee cross-session R² near zero for every
full-sensor model puts it further away than the able-bodied numbers suggest.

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

## 4. Prep checklist — campaign COMPLETE (Colab, 2026-09-04 → 09-20, ~270 h)

> Run on Colab rather than the university machine (access fell through). Actual
> wall clock ~270 h against the ~46 h/16-core estimate — Colab's ~8 vCPUs plus
> the subject-5 re-run. Every stage completed; nothing was cut for time.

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
- [x] Colab runtime confirmed at 8 cores / 6 jobs; all seven stages run to
      completion, 12 subjects × 3 seeds
- [x] subject 5's shipped-NaN defect found, pre-registered away (rules 12–13)
      and re-run clean mid-campaign (`ANOMALIES.md`)
- [x] results audited: guards green, arithmetic re-derived, figure hash chain
      verified (§5)

## 5. Reporting commitments — DISCHARGED 2026-09-20

Results are written up as `RESULTS.md` §B with per-subject provenance under
`results/uni/`; §1 above carries the n = 12 verdicts; §A is marked superseded
and names the two of its findings that did not replicate. The campaign killed
two findings this document called likely (V2's magnitude, V3 entirely) and one
it called the largest untried lever (V6) — all reported above with the
prominence the originals had. The four standing honesty rules applied
unchanged (`DIRECTIONS.md` §9).

**Audit trail for anyone re-checking the numbers:** `summary.json` sha256
`5379cf8029239072955efdbfbe9b21b97711ab4dbf07fca0074f3a8aa96fea65`, the same
hash carried in `results/uni/figures/figures_manifest.json` and in each
figure's footer; `mismatches: []`, `non_finite_dropped: 0`, `not_run: []`.
Independent re-derivations that passed: every energy ratio equals CNN pJ / SNN
pJ; CNN ×0.06 = 1,756 nJ, identical to the n = 1 measurement; SNN energy
910–1,056 nJ across twelve subjects (968 nJ at n = 1).

**What is NOT settled and must not be quoted as if it were:** V5 rests on two
able-bodied subjects; the V2 point estimate moves between 3.66× and 6.62×
with the in-gate tie-break, because the CNN accuracy-vs-width curve is
non-monotonic (quote the 1.68× floor when a single defensible number is
needed); and no figure anywhere is a hardware measurement.

## Corrections, 2026-12-30

Added at the end so the dated plan above stays as it was. No result changed.

- **SNN width (V8, section 1 and the V8 verdict).** "Peaks at ×0.25 in all ten
  able-bodied subjects" is wrong. All ten score higher at ×0.25 than at ×1.0,
  but the best width varies: ×0.25 in five, ×0.125 in two, ×0.15 in two and
  ×0.1 in one (table in `RESULTS.md` §B.8). The nominal ×1.0 is also not the
  least accurate width on average: ×0.06 is (0.507 against 0.517).
- **SNN size at ×0.06.** 4,818 parameters, not 4,879. It is still within 5 % of
  the CNN (4,638).
- **Hash of `summary.json`.** The current file, with V8 included, is
  `8980c1f8ebc268a9550777850ff3013dee2b10a587143a4357b1fc9d7b6f93e1`. The
  `5379cf80…` hash in the audit trail above is the version committed on
  2026-09-26, before V8 was added.
