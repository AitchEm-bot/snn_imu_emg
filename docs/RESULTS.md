# Results — Multi-Rate SNN on NinaPro DB8

> **Note, 30 December 2026.** This is the dated lab record, kept as it was written.
> For current figures use the [README](../README.md). The 6.51× and 56–164× energy
> ratios below use a simpler price that favours the SNN, and compare only with
> all-sensor CNNs.

> ## READ THIS FIRST — §B is the settled record (n = 12)
>
> **The project's goal was higher accuracy at lower energy. Only half of it was
> achieved.** At twelve subjects the spiking model is several-fold cheaper *at
> matched* cross-session accuracy, but it does not reach the CNN's accuracy in
> most subjects, and cross-subject pretraining does not close the gap. §B is the
> pre-registered campaign that settled this; §A is the single-subject work that
> generated the hypotheses; §1–§10 are a withdrawn prior record.
>
> | | prior record (§2–§7) | n = 1 (§A) | **n = 12 (§B)** |
> |---|---|---|---|
> | SNN accuracy, calibrated cross-session | R² 0.8221 *(within-session)* | 0.650 median | **0.5169 ± 0.111** median (able-bodied) |
> | energy at matched accuracy | 4.4×–5.7× | ≈1.8× | **6.51× median**, range 1.68–20.43×; **floor 1.68×** in every subject |
> | matched CNN | ×0.20 / ×0.25 | ×0.06 | per subject, ×0.06 → ×0.5 (8 of 10 matched) |
> | SNN reaches the best CNN | — | never | **3 of 12 subjects** (ceiling claim dead) |
> | cross-subject (LOSO) transfer | untested | untested | **−0.41 R²** — fails |
> | best sensor set, amputees | — | IMU-dominant | **EMG-only** (+0.63 over full sensors) |
>
> Sections 1–10 were produced under a train/test split since removed as a bug
> (§1.1): acquisition 3, DB8's designated held-out session, was being trained on,
> so every accuracy figure in them is a *within-session* score. They are retained
> because a result that was withdrawn is part of the evidence, not an
> embarrassment to delete.
>
> Every energy figure anywhere in this file is **estimated from published
> per-operation constants, not measured on neuromorphic silicon.**

---

## B. The n = 12 validation campaign (2026-09-20) — supersedes §A

The pre-registered campaign of `VALIDATION.md`, run on Google Colab over
**~270 h** (2026-09-04 → 09-20; the estimate was 80–140 h), **12 subjects × 3
seeds**, one stage per design factor. Raw outputs live under `results/uni/` on
the campaign Drive; the factor table is `summary.json`
(sha256 `5379cf8029239072…`; since V8 was added, `8980c1f8ebc268a9…`),
figures in `results/uni/figures/`.

**Audit status — every pre-registered guard green** (`COLAB.md` §7–§8):
`mismatches: []`, `non_finite_dropped: 0`, `not_run: []`, 12 subjects at 3
seeds each, amputees never pooled, and each figure's manifest hash matches the
summary it was drawn from. Arithmetic independently re-checked: every quoted
ratio equals CNN pJ / SNN pJ; CNN ×0.06 costs **1,756 nJ**, the identical
figure measured at n = 1; SNN energy is **910–1,056 nJ** across all twelve
subjects (968 nJ at n = 1). Subject 5 ran clean under the non-finite data rule
(§2 rule 12) after the incident in `ANOMALIES.md`.

Metric throughout: **median per-DOF R², calibrated INPUTS-ONLY** (the
glove-less headline, §2 rule 2). Groups are mean ± SD **across subjects**,
seeds averaged within subject first. **Every energy figure is estimated from
published per-operation constants, never hardware-measured.**

### B.1 V1 — evaluation protocol (confirmed; smaller than n = 1, and asymmetric)

Able-bodied (n = 10), median per-DOF R²:

| model | within-session* | strict | calibrated (inputs-only) |
|---|---|---|---|
| SNN f4@1111 | 0.8322 ± 0.037 | **0.3276 ± 0.190** | 0.5169 ± 0.111 |
| CNN ×0.06 | 0.6340 ± 0.059 | −0.0027 ± 0.647 | 0.3374 ± 0.210 |
| CNN ×0.25 | 0.8287 ± 0.036 | 0.1274 ± 0.431 | 0.5560 ± 0.136 |
| CNN ×0.5 | 0.8528 ± 0.030 | 0.2414 ± 0.286 | 0.5782 ± 0.128 |

\* best val R² at training time, early-stopping selected (§2 rule 11) — contrast only.

The within→cross collapse replicates at n = 12 but is **~0.50 R² for the SNN**
and ~0.64 for the small CNN, not the ~0.7 the n = 1 work suggested. The
result that is new, and larger than the headline itself:

> **Under strict evaluation the SNN holds 0.328 while every CNN collapses**
> (best 0.241 at ×0.5; ×0.06 reaches −0.003). Within-session the CNN ×0.5
> *beats* the SNN (0.853 vs 0.832). The SNN is not a better regressor — it is
> markedly less sensitive to the doff/don session shift.

**Amputees (n = 2) fail cross-session in both architectures** with the full
sensor set: SNN −0.0651 ± 0.334, best CNN (×0.5) −0.0104 ± 0.302, against
within-session 0.759 / 0.755. See B.4 — EMG-only is the exception.

### B.2 V2 — energy at matched accuracy: several-fold, not ≈1.8×

Matched pairs found per subject under the frozen rule (gate |Δ median| ≤ 0.02,
closest gap wins). **8 of 10 able-bodied subjects matched**; S1 and S9
bracketed; **neither amputee matched** (no ratio quoted for them).

| subject | matched CNN | Δ median | CNN/SNN energy |
|---|---|---|---|
| S2 | ×0.25 | −0.0025 | 8.38× |
| S3 | ×0.5 | −0.0063 | 19.99× |
| S4 | ×0.125 | +0.0137 | 3.57× |
| S5 | ×0.5 | +0.0099 | 20.43× |
| S6 | ×0.06 | −0.0062 | 1.68× |
| S7 | ×0.1 | +0.0063 | 2.66× |
| S8 | ×0.25 | −0.0118 | 8.62× |
| S10 | ×0.15 | −0.0200 | 4.63× |

> **Median 6.51×, range 1.68×–20.43× (n = 8), estimated, not hardware-measured.**

**Why this is ~4× the n = 1 figure, and it is not the SNN that moved.** At
n = 1 the matched CNN ×0.06 scored 0.6513 on **one seed**; at three seeds the
same model on the same subject scores **0.5972**, while the SNN is unchanged
(0.6466 → 0.6610). The pre-registration's "3 seeds both sides" rule (§2 rule 5)
existed precisely to catch an optimistic single-seed comparator, and it did.

**Robustness — the point estimate is soft, the direction is not.** The CNN
accuracy-vs-width curve is **non-monotonic** (S4 swings 0.39 R² between
adjacent widths; S3 dips then jumps 0.11), which is the "matching on noise"
hazard named in A.14. Four subjects have more than one width inside the gate,
so the tie-break matters:

| rule applied to the in-gate widths | median | range |
|---|---|---|
| **pre-registered** (closest gap) | **6.51×** | 1.68–20.43× |
| most conservative (smallest in-gate ratio) | 3.66× | 1.68–19.99× |
| most favourable (largest in-gate ratio) | 6.62× | 1.68–20.66× |

A statement that survives every tie-break, the gate, and the curve noise —
**the cheapest CNN that is not less accurate than the SNN still costs more, in
all ten able-bodied subjects: minimum 1.68×, median 3.75×.** Quote this as the
floor and the 6.51× as the pre-registered point estimate, never the maximum.

### B.3 V3 — the accuracy ceiling claim is DEAD by its own criterion

§1 declared: *if any V2-config SNN reaches within 0.02 of the CNN's per-subject
best median, the ceiling claim is dead.* Three subjects qualify:

| subject | SNN − best CNN | |
|---|---|---|
| S2 | +0.0034 | inside the gate |
| S3 | **−0.0063** | SNN beats every CNN width |
| S8 | **−0.0118** | SNN beats every CNN width |

Across able-bodied subjects the mean ceiling gap is **+0.0722 ± 0.069**
(amputees +0.0547 ± 0.032). So the honest form is: **the SNN matches or beats
the best CNN in 3 of 12 subjects and otherwise sits ~0.07 below it** — not
"no SNN configuration reaches the CNN's accuracy".

### B.4 V4 — sensors: the n = 1 finding inverted, and so did the amputees

Absolute calibrated inputs-only medians (CNN):

| arm | able-bodied ×0.06 | ×0.5 | **amputee ×0.06** | ×0.5 |
|---|---|---|---|---|
| full (EMG+16 IMU) | 0.3374 | 0.5782 | **−0.3516** | −0.0104 |
| **EMG-only** | **0.4276** | **0.6320** | **+0.2816** | **+0.3037** |
| IMU-only | 0.4066 | 0.5268 | −0.6791 | −0.0611 |
| 8 IMUs | 0.3114 | 0.4379 | −1.1253 | −0.5285 |

Two reversals of §A.5/A.12, both against the direction the n = 1 work predicted:

1. **The IMU does not carry the signal cross-session.** EMG-only is *better*
   than the full sensor set for able-bodied subjects at every width
   (+0.090 / +0.043 / +0.054), and the 8-IMU subset is worse, not equal.
2. **The amputee inversion fired** — the outcome §1 named "the single most
   consequential possible outcome". For amputees every IMU-bearing model is
   **negative**, and dropping to EMG alone is worth **+0.63 R²** at ×0.06. It
   is present in both amputees independently (S11 +0.619, S12 +0.648), not one
   outlier.

> For the population a prosthesis is built for, the full multimodal model does
> not work cross-session and an **EMG-only** model does (~+0.28 to +0.30).

### B.5 V5 — encoding: multi-rate wins cross-session (n = 2 able-bodied)

Three-arm rate ablation, 3 seeds, on S1, S2, S11, S12:

| arm | able-bodied io | Δ vs multi-rate | est. energy |
|---|---|---|---|
| **phase_accumulator (multi-rate)** | **0.6662 ± 0.002** | — | 990 nJ |
| downsample_common (74 Hz) | 0.5077 ± 0.111 | −0.1586 | 300 nJ |
| resample_common | 0.5601 ± 0.046 | −0.1061 | 1,420 nJ |

The multi-rate arm is **most accurate and middling in energy** — it is not
dominated by either control. This overturns §5's within-session verdict ("C1 is
not supported") under the honest protocol and confirms the A.15 side-effect
that the fast clock matters cross-session. **Caveat that must travel with it:
n = 2 able-bodied subjects.** Amputee arms are all negative and noisy
(multi-rate −0.1009 ± 0.314).

### B.6 V6 — cross-subject training: the bet lost, decisively

Leave-one-subject-out SNN scored **zero-shot** on the held-out person, against
that person's own per-subject SNN:

| group | LOSO | own | Δ |
|---|---|---|---|
| able-bodied (n = 10) | 0.1033 ± 0.163 | 0.5169 ± 0.111 | **−0.4136 ± 0.186** |
| amputee (n = 2) | −0.6768 ± 0.387 | −0.0651 ± 0.334 | −0.6117 ± 0.053 |

**Negative in all twelve subjects** (−0.124 to −0.724). Eleven other people's
data does not substitute for the subject's own. This was the campaign's
accuracy bet and it failed cleanly.

### B.7 V7 — EMG-only: the energy advantage is contingent on the dense input

Pre-registered in `VALIDATION.md` V7 **before this stage ran**, falsification
criterion stated in the same breath. Run 2026-09-22; same 12 subjects × 3
seeds, same gate, same metric, CNN re-swept at all six widths.

**H1 (energy) is REFUTED.** The pre-registration said: if the EMG-only median
matched ratio does not exceed the full-sensor 6.51×, "sparsity suits spike
coding" is reported unsupported. It is **3.37×**.

| | full sensors | EMG-only |
|---|---|---|
| matched pairs (able-bodied) | 8 / 10 | 8 / 10 |
| ratio median | **6.51×** | **3.37×** |
| ratio range | 1.68–20.43× | **0.52–17.30×** |
| subjects where the matched CNN is *cheaper* | none | **2** — S5 (0.53×), S9 (0.52×) |
| floor: cheapest CNN that is not less accurate | ≥1.68× in all ten | **0.52× — the floor claim does not survive** |

**Why it failed is the useful part.** Removing the IMU makes the CNN far
cheaper than it makes the SNN:

| | full | EMG-only | saving |
|---|---|---|---|
| CNN ×0.06 | 1,756 nJ | 286 nJ | **6.1×** |
| CNN ×0.5 | 20,995 nJ | 9,231 nJ | 2.3× |
| SNN f4@1111 | ~1,026 nJ | ~550 nJ | 1.9× |

The CNN's cost scales with input dimensionality (352 → 64 channels) and at
small widths the input layer dominates. The SNN's does not: its cost is
dominated by the **EMG branch, which fires on every one of the 222 ticks
(duty 1.000)**, while the three IMU branches it shed fired only 29, 29 and 14
times. *The SNN gave up its cheap branches and kept its expensive one.*

The same asymmetry appears on accuracy — the ceiling gap **widens** from
+0.072 to +0.085, i.e. the CNN gained more from dropping the IMU than the SNN
did. Taken together:

> The full-sensor 6.51× was substantially **the conventional baseline being
> badly served by dense, resampled multi-rate input**, not intrinsic spiking
> efficiency. The spiking advantage is largest exactly where the comparator is
> worst-served, and it shrinks by half — reversing outright in 2 of 10
> subjects — on the sensor set that actually works better.

**H2 (amputees) is SUPPORTED.** EMG-only is the only SNN configuration with
positive cross-session accuracy for either amputee:

| | S11 | S12 | group |
|---|---|---|---|
| full-sensor SNN | 0.1711 | **−0.3013** | −0.0651 ± 0.334 |
| EMG-only SNN | **0.3577** | **0.2360** | **+0.2968 ± 0.086** |

Neither amputee yields a matched pair, so **no energy ratio is quoted for
them**. They also disagree on architecture: for S11 every CNN is more accurate
than the SNN *and* the cheapest (×0.06, 286 nJ) is cheaper than it; for S12 the
SNN beats every CNN width (ceiling gap −0.0347). At n = 2 that is a split
decision, not a finding.

**H3 (accuracy) is split as predicted.** EMG-only minus full-sensor SNN:
able-bodied **+0.0294 ± 0.142** — the SD is five times the mean, so no effect —
and amputee **+0.3620 ± 0.248**. Dropping the IMU does nothing for able-bodied
subjects and rescues amputees, mirroring the CNN result in B.4.

### B.8 V8 — capacity: the campaign measured the SNN at its worst operating point

Pre-registered in `VALIDATION.md` V8 **before this stage ran**, with its
falsification criteria stated in the same breath. Run 2026-09-26; both
architectures swept over the same six fractional multipliers of their own
nominal design, plus each one's ×1.0. 12 subjects × 3 seeds, all §2 rules
unchanged. Guards green (`mismatches: []`, `non_finite_dropped: 0`).

| | SNN energy | SNN median R² | | CNN energy | CNN median R² |
|---|---|---|---|---|---|
| ×0.06 | 61 nJ | 0.507 ± 0.099 | | 1,756 nJ | 0.337 ± 0.210 |
| ×0.1 | 108 nJ | 0.554 ± 0.098 | | 2,771 nJ | 0.444 ± 0.195 |
| ×0.125 | 128 nJ | 0.573 ± 0.102 | | 3,765 nJ | 0.491 ± 0.147 |
| ×0.15 | 152 nJ | 0.566 ± 0.114 | | 4,798 nJ | 0.482 ± 0.172 |
| ×0.25 | 248 nJ | **0.584 ± 0.107** | | 8,519 nJ | 0.556 ± 0.136 |
| ×0.5 | 487 nJ | 0.553 ± 0.120 | | 20,995 nJ | 0.578 ± 0.128 |
| ×1.0 | 1,026 nJ | 0.517 ± 0.111 | | 57,818 nJ | **0.596 ± 0.123** |

**H1 SUPPORTED, and more strongly than hypothesised.** The pre-registration
asked only whether ×0.5 stayed within 0.02 of ×1.0. In fact **SNN accuracy
peaks at ×0.25 and declines toward ×1.0**: the nominal configuration — the one
every number in §B.1–B.7 was measured on — is simultaneously the *least
accurate* point on its own frontier (0.517) and the *most expensive*
(1,026 nJ). This holds in **every single able-bodied subject**: all ten peak
below ×1.0, gains +0.024 to +0.160, peak widths clustering at ×0.125–×0.25.

| subject | best width | best | at ×1.0 | gain |
|---|---|---|---|---|
| S1 | ×0.15 | 0.7156 | 0.6610 | +0.055 |
| S2 | ×0.25 | 0.7266 | 0.6647 | +0.062 |
| S3 | ×0.25 | 0.5584 | 0.4824 | +0.076 |
| S4 | ×0.25 | 0.5851 | 0.4248 | **+0.160** |
| S5 | ×0.15 | 0.6221 | 0.5622 | +0.060 |
| S6 | ×0.25 | 0.6270 | 0.5085 | +0.119 |
| S7 | ×0.125 | 0.7045 | 0.6445 | +0.060 |
| S8 | ×0.1 | 0.4536 | 0.3733 | +0.080 |
| S9 | ×0.125 | 0.4783 | 0.4543 | +0.024 |
| S10 | ×0.25 | 0.4889 | 0.3934 | +0.096 |

The mechanism is ordinary over-parameterisation: 160,018 parameters against
8,000 training windows is roughly twenty parameters per sample, and the excess
capacity is spent fitting session-specific structure that does not transfer.
That is consistent with B.1 (the SNN's edge is session robustness) and with
A.15 (halving the encoder receptive fields cost no accuracy).

**The energy result changes by more than an order of magnitude.** Matching each
SNN operating point to the accuracy-matched CNN inside the same 0.02 gate:

| SNN | matched CNN | ratio |
|---|---|---|
| ×0.06 (61 nJ, 0.507) | ×0.125 (3,765 nJ, 0.491) | 61.9× |
| ×0.1 (108 nJ, 0.554) | ×0.25 (8,519 nJ, 0.556) | 78.9× |
| ×0.125 (128 nJ, 0.573) | ×0.5 (20,995 nJ, 0.578) | **163.7×** |
| ×0.15 (152 nJ, 0.566) | ×0.25 (8,519 nJ, 0.556) | 56.2× |
| ×0.25 (248 nJ, 0.584) | ×0.5 (20,995 nJ, 0.578) | 84.7× |

> **56×–164×**, against the **6.51×** of B.2. The published figure was not
> wrong as a measurement; it was a measurement of one badly-chosen operating
> point. Estimated, not hardware-measured.

**V3's ceiling is gone at the group level, not merely in 3 of 12 subjects.**
Adding CNN ×1.0 does make it the new best CNN (0.596), exactly as the
pre-registration warned it might. But the best SNN (×0.25, 0.584) now sits
**0.0118** below it — inside the 0.02 gate. The ceiling reported in B.3 was an
artefact of comparing the SNN only at its worst point.

**What this does NOT show.** It is not evidence that spiking computation is
intrinsically efficient; B.7 already established that the advantage shrinks by
half on EMG-only input, because the CNN is the one penalised by dense
resampled multi-rate input. V8 says the *magnitude* of the published advantage
was set by an arbitrary choice of operating point on one side of the
comparison.

**Status of B.2/B.3.** Those sections remain correct as measurements of the
nominal configuration and are left as published. They should no longer be
quoted as *the* architecture result; B.8 supersedes them for any claim about
what the two architectures can achieve.

### B.9 What the campaign settles

§1 defined the project's working conclusion as a conjunction: *"SNN cannot be
used" = V2 ≤ ~2× **and** V3 holding **and** V6 failing.* At n = 12:

| leg | outcome |
|---|---|
| V2 ≤ ~2× | **broken, and by far more than first measured** — 6.5× at the nominal operating point, **56–164×** once both architectures are compared across their capacity frontiers (B.8); input-dependent (B.7) |
| V3 holds | **broken at the group level** — best SNN 0.584 vs best CNN 0.596, gap 0.0118, inside the gate (B.8); 3 of 12 subjects already at the nominal point (B.3) |
| V6 fails | **holds** — −0.41 R² |

**Two of the three legs broke, so that conclusion does not stand**, and §1
requires saying so with the prominence the original claim had. What replaces it:

- A spiking architecture buys a **several-fold estimated energy advantage at
  matched cross-session accuracy** (floor 1.68×, pre-registered median 6.51×),
  and its edge is specifically **robustness to session shift**, not raw
  accuracy — within-session the CNN still wins.
- **That advantage is contingent on the input, not on spiking itself (B.7).**
  On EMG-only inputs — the sensor set that actually works better — it halves to
  3.37× and reverses in 2 of 10 subjects. It is largest where the conventional
  comparator is worst-served: dense, resampled, multi-rate input.
- **And its magnitude was set by an arbitrary operating point (B.8).** Swept
  over capacity, the SNN peaks at ×0.25 — more accurate and four times cheaper
  than the configuration this campaign was built around — and the matched
  ratio becomes 56–164×. Every able-bodied subject peaks below ×1.0. Efficiency
  claims in this task require capacity-matched frontiers, not matched pairs.
- It does **not** buy accuracy: the SNN reaches the best CNN in only 3 of 12
  subjects, and cross-subject pretraining does not close the gap.
- The dominant design factor is **neither** architecture nor encoding: it is
  **which sensors you use and whether you calibrate**, and for amputees the
  answer inverts to EMG-only.

Still unclaimable, for the same reason as always: nothing here ran on
neuromorphic silicon, so **"spiking enables prosthetics" is not supported** —
and with amputee cross-session R² near zero for every full-sensor model, the
clinical claim is further away than the able-bodied numbers suggest.

---

## A. Cross-session re-measurement (2026-08-21)

> **Superseded by §B** (n = 12). Retained as the single-subject record that
> generated the pre-registered hypotheses. Two of its findings did **not**
> replicate: the ≈1.8× energy ratio (B.2, an optimistic single-seed CNN) and
> "the IMU carries the signal" (B.4, which inverted).

Everything in this section was produced after the split fix, on subject 1, and
supersedes §2–§7. Raw outputs are in `results/probe/`.

### A.1 Two protocols, and why both are reported

`splits.calibration_repetitions` in `configs/data.yaml` selects between them.

| protocol | what the model is given | what it models |
|---|---|---|
| **strict** | A3 normalised with A1+A2's statistics | a device that is never recalibrated after being put on |
| **calibrated** | A3 rep 1 re-fits the normaliser and is **excluded** from test; rep 2 is scored through it | a device that calibrates for a few seconds on don |

Train and val keep the training statistics under both. Only the deployment side
is recalibrated, and never on the windows being scored. **Off by default** — it
moves the headline by 8×, so it is a protocol decision to be made deliberately.

### A.2 The cross-session collapse

Same weights, same held-out session, scored both ways (`scripts/09`):

| model | params | **strict** mean / median | **calibrated** mean / median |
|---|---|---|---|
| CNN ×0.04 | 3,094 | −0.2074 / 0.1674 | 0.4515 / 0.4991 |
| **CNN ×0.06** | **4,638** | −0.3075 / 0.0555 | **0.5612 / 0.6691** |
| CNN ×0.08 | 6,218 | −0.0817 / 0.0920 | 0.5953 / 0.6637 |
| CNN ×0.10 | 8,327 | −0.2216 / 0.0682 | 0.5827 / 0.6488 |
| CNN ×0.12 | 11,164 | −0.0465 / 0.1542 | 0.6657 / 0.7720 |
| CNN ×0.15 | 15,239 | −0.2055 / 0.1898 | 0.6425 / 0.7224 |
| CNN ×0.18 | 19,969 | 0.0982 / 0.1631 | 0.6656 / 0.7678 |
| CNN ×0.20 | 23,268 | 0.1104 / 0.2282 | 0.6825 / 0.7678 |
| **CNN ×0.25** | 32,178 | 0.0791 / 0.2830 | **0.6948 / 0.7887** ← best anywhere |
| CNN ×0.35 | 54,967 | 0.1072 / 0.2623 | 0.6596 / 0.7758 |
| CNN ×0.5 | 100,178 | 0.1297 / 0.1903 | 0.6690 / 0.7846 |
| CNN ×1 | 343,698 | 0.1432 / 0.2005 | 0.6933 / 0.7821 |
| CNN ×2 | 1,260,818 | 0.1803 / 0.2678 | 0.6846 / 0.7900 |
| **SNN** | **221,458** | −0.1035 / 0.4510 | **0.5544 / 0.6497** |

Validation R² (same sessions as training) is **0.82–0.89** for these same runs.
So the three regimes are:

**within-session ≈ 0.85  →  cross-session ≈ 0.10  →  cross-session calibrated ≈ 0.55–0.69**

Both architectures collapse identically, which makes this a property of the
**problem**, not of one model. Training is not broken: val R² matches or beats
the previously published test numbers.

**The cause is first-order and fixable.** With encoders fitted on A1+A2, mean
peak receptive-field activation on A3 falls only **1.5% (acc), 1.4% (gyro), 2.3%
(mag)** — the encoders still represent the session fine. What moves is the
per-channel offset and scale, which is what re-donning the band does, and what
recalibration corrects.

*Exception, for limitations:* **3 of 48 magnetometer channels have >50% of A3
outside their tiled range** (worst 83%), plus one accelerometer channel at 73%.
Those channels are substantially blind on the held-out session.

### A.3 C2 re-measured: 1.22×, not 4.4×–5.7×

Under calibration the SNN scores 0.5544. Only **CNN ×0.06** falls inside the
`max_r2_gap = 0.02` fairness gate. Widths ×0.04–×0.12 were trained specifically
to find it, per the pre-registered `cnn_baseline.yaml → capacity_matching` rule.

| | R² | gap | energy/prediction |
|---|---|---|---|
| **SNN** (221,458 params) | 0.5544 | — | **1,436 nJ** |
| **CNN ×0.06** (4,638 params) | 0.5612 | **0.0068** | **1,756 nJ** |

**1.22× at matched accuracy**, estimated, one matched point, one subject.

Where the old number went:

```
SNN:  1,469,285 SynOps + 126,144 neuron updates = 1,595,429 ops
CNN:                                                381,790 ops
                                    → the SNN does 4.18× MORE work

5.111× (accumulate vs multiply-accumulate)  ÷  4.18× (op count)  =  1.22×
```

The old 5.72× decomposed as 5.111 × 1.119 — the SNN was doing roughly the *same*
op count as its "matched" CNN, because that CNN was only matched under the
within-session protocol. Against a genuinely matched CNN the op-count penalty
appears and consumes the arithmetic advantage.

**One width lower, at ×0.04, the ratio is 0.89× — the CNN is outright cheaper.**
The sign is one step away.

**The SNN needs 47.7× more parameters (221,458 vs 4,638) to tie.** §2's remark
that "the SNN is not the more efficient learner" was an understatement.

**Metric-dependent — see A.11.** Matching on the *mean* under inputs-only
calibration moves the pair to ×0.12 and the ratio to ~2.6×; under the *median*
no CNN is inside the gate. The gate metric must be fixed before this is quoted.

**No bracket is available.** §3 reported a range because quoting one side selects
a number. Here there is no CNN below the SNN within reach — ×0.04 drops to
0.4515, a gap of 0.103 — so this is a single matched point with the CNN slightly
*above*, and it should be quoted with that limitation attached.

### A.4 Training-set size does not buy cross-session accuracy

Five budgets, same seed, same val and test (`results/probe/lc_*`):

| train windows | val R² *(within-session)* | strict mean / median | **calibrated** mean / median | DOFs > 0.5 |
|---|---|---|---|---|
| 1,000 | 0.7750 | 0.0743 / 0.4475 | 0.5062 / 0.6311 | 12/18 |
| 2,000 | 0.8283 | 0.0921 / 0.3019 | 0.5537 / 0.6584 | 13/18 |
| 4,000 | 0.8333 | −0.1035 / 0.4510 | 0.5544 / 0.6497 | 14/18 |
| **8,000** | 0.8546 | −0.1527 / 0.3762 | **0.5898 / 0.6623** | **15/18** |
| 16,000 | **0.8606** | 0.1675 / 0.4794 | 0.5164 / 0.5998 | 13/18 |

**A 16× increase in training data moves calibrated accuracy by ≤0.08 R², and the
optimum is 8,000, after which it declines.** Meanwhile within-session accuracy
climbs monotonically — the 16,000 run has the best validation score of all five
and the worst cross-session score. Extra capacity is spent memorising sensor
placement.

Note also that the strict column scatters across a 0.32 range with no trend while
the calibrated column sits in a 0.08 band: **a broken protocol cannot support a
learning curve at all**, because it is measuring misalignment rather than
learning.

**8,000 is independently the geometric optimum.** Windows are 200 ms taken every
20 ms, so they overlap 90%; a budget of 8,000 selects one window every 220 ms —
the largest budget whose selected windows do not overlap at all. Only ~9,318
non-overlapping windows exist in the training sessions.

### A.5 Which sensors are doing the work

Three arms, identical clock (1111 Hz, 222 ticks), budgets and seed. Only the
input modalities differ (`configs/data_emg_only.yaml`, `data_imu_only.yaml`).

**Accuracy, calibrated:**

| arm | SNN (params) | CNN ×0.06 | ×0.12 | ×0.25 | ×0.5 | ×1 |
|---|---|---|---|---|---|---|
| full | **0.5544** (221,458) | 0.5612 | 0.6657 | **0.6948** | 0.6690 | 0.6933 |
| EMG-only | 0.4774 (59,666) | 0.3327 | 0.4197 | 0.4812 | 0.5243 | 0.5306 |
| **IMU-only** | 0.4885 (164,114) | 0.4518 | 0.6008 | **0.6743** | 0.6767 | 0.6694 |

**Removing EMG costs the CNN 0.02 R². Removing the IMU costs it 0.21.**

The IMU carries the signal. This is not the wrist-orientation sensor it sounds
like: DB8 uses **16 IMUs co-located with the 16 EMG electrodes** on the muscle
bellies (`acc: columns: 48 # 16 sensors x 3 axes`), so those accelerometers read
mechanical muscle deformation, not just limb pose.

*For the device:* EMG electrodes are the component needing skin contact, gel or
dry-electrode design, and careful placement, and they drift with sweat and
impedance. **Dropping them costs ~0.02 R².** That is the most directly useful
engineering result here.

**Energy, at calibrated accuracy:**

| arm | SNN R² | SNN energy | SynOps | matched CNN | **ratio** |
|---|---|---|---|---|---|
| full | 0.5544 | 1,436 nJ | 1,469,285 | ×0.06 (0.5612, gap 0.0068) | **1.22×** |
| **EMG-only** | 0.4774 | **510 nJ** | 452,502 | ×0.25 (0.4812, gap 0.0038) | **5.18×** |
| IMU-only | 0.4885 | 1,083 nJ | 1,162,105 | *none in gate* (closest ×0.06, gap 0.0366) | — |

**The SNN's advantage is 5.18× on EMG alone and 1.22× once the IMU is added.**

Two effects compound. The SNN gets dearer: the IMU's population encoder emits
~8,400 spikes/prediction against EMG's 556, taking the bill from 452K to 1,469K
SynOps. The CNN gets cheaper: EMG-only it needs ×0.25 and 2,637 nJ to reach
0.4812 (its accuracy climbs across the whole width sweep, 0.33 → 0.53), whereas
given the IMU it gets there at ×0.06 for 1,756 nJ.

> **Spike coding pays off on sparse, event-like signals (EMG) and is penalised on
> dense continuous ones (IMU), where convolution is the efficient representation.**

This also reframes §5: the SNN's efficiency comes from **delta-coding EMG**, not
from multi-rate clocking. C1 remains unsupported; the mechanism that does work
was never the one the claim was about.

### A.6 Where the SNN's energy goes

Encoder SynOps by modality, measured over 512 calibrated test windows:

| modality | input units | encoder SynOps/pred | share |
|---|---|---|---|
| gyro | 384 | 436,746 | 39.2% |
| acc | 384 | 436,256 | 39.1% |
| **emg** | **32** | 142,354 | 12.8% |
| mag | 384 | 100,005 | 9.0% |

The encoder is **76% of total SynOps** and the IMU is **87% of the encoder** — so
~66% of everything the SNN spends goes into encoding the IMU. That allocation is
structural, not learned: `n_fields: 8` gives every IMU channel 8 units while
`bipolar: true` gives every EMG channel 2, so the architecture amplifies the IMU
**8×** before any training happens.

Given A.5, the IMU has earned its accuracy budget. Whether it needs **eight**
receptive fields to do so is untested.

### A.7 The central tension, stated plainly

**The SNN wins where the accuracy is too low to be useful, and loses where the
accuracy is adequate.**

- 5.18× at R² 0.4774 — not a usable hand
- 1.22× at R² 0.5544
- best accuracy available anywhere: **0.6948** (CNN ×0.25) or **0.6743**
  (IMU-only CNN ×0.25) — and at those points the SNN is not competitive

**A conventional CNN using only the IMU (0.6743) beats the full SNN (0.5544)
using every sensor.** So the project's goal — higher accuracy at lower energy —
is **not achieved** on this dataset with this architecture.

### A.8 What has NOT been tried, and why that matters

The comparison is **not yet fair to the SNN**. The CNN has been swept across 13
widths spanning 3,094 to 1,260,818 parameters. The SNN has been run at exactly
one size, one architecture, one encoder configuration, for the entire project.
These knobs are untouched:

| knob | current | why it matters |
|---|---|---|
| `rate.n_fields` | 8 | sets 87% of encoder cost. 2–3 could cut SNN energy ~3–4× with the IMU still present |
| `delta.theta_percentile` | 90 | `encoders.yaml` ships a `sweep_percentiles` grid that has never appeared in any reported result |
| `clock.base_rate_hz` | 1111 | §5's `downsample_common` (74 Hz, 15 ticks) was 2.51× cheaper at indistinguishable accuracy — never checked cross-session |
| SNN capacity | 221,458 params, fixed | the CNN got a 13-point sweep; the SNN got none |

`encoders.yaml` states, on the delta threshold: *"THIS KNOB SETS THE ENERGY
RESULT — never report a single value, always report the sweep."* That instruction
has not been followed.

**Until those sweeps exist, the honest statement is "an untuned SNN lost to a
tuned CNN," which is not the same claim as "the SNN is worse."**

### A.9 Scope

Subject 1 of 12. One seed for the SNN arms. Calibrated test set is A3 repetition
2 only — **5,642 windows, one performance of each movement** — because
repetition 1 is spent on calibration. All energy estimated, never measured on
silicon. Whether EMG is redundant given the IMU for **amputees** (DB8 subjects 11
and 12) is untested and could plausibly invert.

### A.10 Ridge regression baseline (experiment 11)

The baseline nobody had run. Standard windowed features — EMG: RMS, MAV,
waveform length, zero crossings per channel; IMU: mean and SD per channel —
closed-form ridge, alpha chosen on val, same splits and protocols as everything
above (`scripts/11_ridge_baseline.py`, `results/probe/ridge_baseline.json`).

| arm | features | est. energy/pred | strict mean / median | **calibrated** mean / median | DOFs > 0.5 |
|---|---|---|---|---|---|
| full | 352 | ~48 nJ | −1.17 / −0.28 | **0.392 / 0.494** | 9/18 |
| EMG-only | 64 | ~18 nJ | 0.02 / 0.44 | **0.440 / 0.481** | 9/18 |
| IMU-only | 288 | ~30 nJ | −1.52 / −0.65 | **0.238 / 0.392** | 7/18 |

*Energy counts the linear layer as MACs and feature extraction as adds, at the
same per-op constants as the networks; estimated, not measured.*

Three readings:

- **The networks earn their keep.** Linear gets 0.39–0.44; CNN ×0.25 gets 0.69.
  The +0.25–0.30 gap is real, so "both nets are overkill" is refuted.
- **At ~30× less energy.** ~20–50 nJ against 1,436 (SNN) / 1,756 (CNN ×0.06). A
  0.44 linear decoder at 18 nJ is a genuine frontier point the SNN cannot reach
  on energy — and it sits well inside the ±0.02 gate of nothing, so no ratio is
  quoted.
- **The modality ordering flips.** For the networks IMU beats EMG (0.674 vs
  0.531, A.5); for ridge EMG beats IMU (0.440 vs 0.238). RMS/MAV/WL are decades
  of refined EMG feature engineering; "mean and SD" is a crude IMU summary. The
  IMU's information needs a learned front end; EMG's is reachable linearly. So
  A.5's finding is partly about what a CNN can *extract*, not only about what
  the sensors *contain*.

### A.11 Target re-centring check (experiment 12) — **quote the median, not the mean**

Under the calibrated protocol, `apply_normaliser` re-centres the **targets** as
well as the inputs, using glove labels from the calibration slice. A prosthesis
has no glove. `normalisation.calibrate_targets: false` (and `scripts/09
--no-calibrate-targets`) re-centres inputs only — what a glove-less device can
do — and leaves targets in the space the model was trained to predict.

| model | strict mean / median | calibrated **both** | calibrated **inputs only** | target share of *mean* recovery |
|---|---|---|---|---|
| CNN ×0.06 | −0.308 / 0.056 | 0.561 / 0.669 | **0.176 / 0.651** | — |
| CNN ×0.12 | −0.046 / 0.154 | 0.666 / 0.772 | **0.242 / 0.768** | — |
| CNN ×0.15 | −0.205 / 0.190 | 0.643 / 0.722 | **0.057 / 0.723** | 69% |
| CNN ×0.25 | 0.079 / 0.283 | 0.695 / 0.789 | **0.277 / 0.774** | 68% |
| CNN ×1 | 0.143 / 0.201 | 0.693 / 0.782 | **0.337 / 0.787** | 65% |
| CNN ×2 | 0.180 / 0.268 | 0.685 / 0.790 | **0.357 / 0.800** | 65% |
| **SNN** | −0.104 / 0.451 | 0.554 / 0.650 | **0.228 / 0.691** | 50% |

Across CNN widths, re-centring the targets accounts for a median **73% of the
*mean* recovery and 1% of the *median* recovery.**

- **The median story is robust.** Re-centring the sensors — which a device can do
  alone — takes the typical joint from ~0.25 to ~0.77. Almost all of it; no glove
  required.
- **The mean was inflated.** The 0.69 "calibrated mean" quoted in A.2–A.3 leans
  on re-zeroing the glove for one or two joints (DOF 18: glove offset shifts 1.08σ
  between sessions, strict R² −3.07). A glove-less device gets a **mean of
  ~0.18–0.36**, not 0.69.
- **Therefore the median is the honest summary.** The mean is dominated by a
  couple of degenerate joints whose *label* offset, not the user's movement,
  moves between sessions. (The CyberGlove is itself re-donned, so part of that
  offset is artefact of the reference, not of the decoder.)

**Consequence for C2 — flagged, not acted on.** The fairness gate matches on the
*mean*. Under inputs-only calibration the matched CNN moves from ×0.06 to
**×0.12** (gap 0.014) and the ratio from 1.22× to **~2.6×**; under the *median*
no CNN sits within 0.02 of the SNN at all (×0.06 at 0.040, ×0.08 at 0.048). So
the matched pair — and the headline ratio — is **metric- and protocol-dependent
within a factor of ~2**, and matching on a mean dominated by outlier joints is
matching on noise. The right move is to gate on a robust metric (median, or mean
over non-degenerate DOFs), **declared before looking**, then re-match once. That
is a decision to be made, not one made here. Until it is, C2 is honestly
"between ~1.2× and ~2.6× depending on the accuracy summary, one seed, one
subject."

### A.12 IMU sensor-count ablation (experiment 13)

DB8 uses sixteen IMUs. How few are enough? IMU-only CNN, same clock, budgets and
seed as A.5; subsets **pre-declared** as every 2nd / 4th / 8th / 16th sensor by
index, chosen before any number was seen (`configs/data_imu_k*.yaml`,
`results/probe/sensor_count_k*.json`).

| IMUs | input cols | CNN ×0.06 | ×0.12 | ×0.25 | ×0.5 | best median |
|---|---|---|---|---|---|---|
| **16** | 48 | 0.452 | 0.601 | 0.674 | **0.677** | 0.779 |
| **8** | 24 | 0.494 | 0.620 | 0.586 | **0.638** | 0.748 |
| 4 | 12 | 0.428 | 0.483 | 0.491 | **0.511** | 0.590 |
| 2 | 6 | 0.066 | −0.020 | −0.050 | −0.049 | 0.054 |
| 1 | 3 | 0.044 | −0.030 | −0.058 | −0.114 | 0.017 |

*Calibrated-both, mean R²; one seed.*

- **Eight IMUs keep almost everything** (−0.04 mean, −0.03 median vs sixteen).
- **Four costs ~0.17.** The knee is between four and eight.
- **Two or one is useless** — R² ≈ 0, not a graceful decline. With the
  pre-declared rule those two sit at index 0 and 8, which may simply be the wrong
  muscles; a *training-data-driven* selection of the best 2–4 positions is the
  obvious follow-up, and must select on training data only.

For the device: **half the sensors for 5% of the accuracy** is a strong
manufacturability result; below that, placement starts to matter and it has not
been optimised here.

### A.13 What A.10–A.12 change

- The **median** R² is the number to carry forward; the mean is unstable under
  the only protocol a glove-less device can run.
- **C2 is not a point.** It is ~1.2×–2.6× depending on the accuracy summary and
  calibration variant; the gate metric must be fixed before it is quoted again.
- The networks beat a linear decoder by +0.25–0.30 — but the linear decoder
  costs ~30× less energy, and is the frontier point at the low end.
- Eight IMUs, no EMG, is the current best simple-sensor configuration on this
  subject: ~0.64 mean / 0.75 median calibrated.

### A.14 C2 re-matched on a declared metric (experiment 12b)

A.11 showed the matched pair moves with the metric. So the metric was fixed
first and applied once (`scripts/13_c2_rematch.py`, declaration in its
docstring, output `results/probe/c2_rematch.json`):

- **metric** = median per-DOF R² — robust to the degenerate joints, no threshold
- **protocol** = calibrated, **inputs only** — what a glove-less device can run
- **gate** = |Δ median| ≤ 0.02; **no CNN inside → no ratio, bracket only**

| protocol | SNN median | CNNs inside the gate | verdict |
|---|---|---|---|
| **calibrated, inputs only** (headline) | 0.6911 | **none** — ×0.06 at −0.040, ×0.15 at +0.032 | **no ratio quoted.** Bracket: ×0.06 (0.651, **1.22×**) below, ×0.15 (0.723, **3.34×**) above |
| calibrated, both (continuity) | 0.6497 | ×0.06, ×0.08, ×0.10 | closest ×0.10 (Δ −0.0009) → **1.93×** |

**So C2, on the declared metric and the glove-less protocol, is not a number.**
The SNN's median sits between two CNN widths, neither within 0.02, and the
energy ratio is somewhere between 1.2× and 3.3×. That is wide because the CNN's
accuracy is flat across ×0.06–×0.10 (0.64–0.65) and then jumps at ×0.12 — there
is no CNN *at* the SNN's accuracy to compare against. One seed per model; the
SNN's own median moved 0.650 → 0.691 between the two calibration variants while
the CNNs barely moved, which is itself a one-seed warning.

What would settle it: train CNN widths in the ×0.10–×0.15 gap, and add seeds to
the SNN. Both are in the university run's remit. Until then the honest line is:
**"between ~1.2× and ~3.3× at matched median accuracy; not quotable as a point."**

### A.15 Experiment 14 — the SNN sweep, complete

12 configurations × 3 seeds (`results/probe/snn_sweep/sweep_summary.json`):
`n_fields` {2, 3, 4, 8} × `base_rate_hz` {74, 148, 1111}, θ held at 90, budgets
as A. Accuracy is the **inputs-only median** (the declared metric, A.14); energy
is (SynOps + updates) × 0.9 pJ, estimated.

| config | params | SynOps/pred | nJ | inputs-only median (±SD, 3 seeds) |
|---|---|---|---|---|
| f2 @ 74 Hz | 129,298 | 66,424 | **73** | 0.388 ± 0.080 |
| f2 @ 148 Hz | 129,298 | 123,316 | 136 | 0.494 ± 0.014 |
| f2 @ 1111 Hz | 129,298 | 434,778 | 505 | 0.619 ± 0.019 |
| **f4 @ 1111 Hz** | 160,018 | 949,097 | **968** | **0.647 ± 0.020** |
| f8 @ 74 Hz | 221,458 | 638,483 | 588 | 0.576 ± 0.019 |
| f8 @ 1111 Hz *(default)* | 221,458 | 1,496,012 | 1,460 | 0.653 ± 0.046 |
| *(other six configs)* | | | | *0.36–0.53, dominated* |

**What tuning bought: energy, not accuracy.**

- **f4 @ 1111 Hz matches the default's accuracy at 2/3 the energy** (0.647 vs
  0.653, well inside seed noise; 968 vs 1,460 nJ). Eight receptive fields per
  IMU channel were never needed; four are free.
- **f2 @ 1111 Hz** gives up ~0.03 median for **2.9× less energy** (505 nJ).
- **No configuration raises the ceiling.** Every swept SNN sits at ≤0.65
  median; CNN ×0.12 reaches **0.768** at 3,720 nJ and stays out of reach.
- **The base rate matters cross-session.** Dropping to 74 Hz costs ~0.08 median
  at every `n_fields` — where the within-session C1 ablation (§5) had found 74 Hz
  *matching* 1111 Hz. The high-rate EMG stream appears to carry information that
  survives the session change; the within-session verdict on C1's controls does
  not simply transfer, and re-running the C1 controls cross-session is now
  warranted before §5 is quoted again.

**C2 under the declared rule (A.14), re-applied once to the tuned SNN:**
f4 @ 1111 Hz (median 0.6466, 3 seeds) vs CNN ×0.06 (0.6513, one seed) — gap
**0.0047, inside the 0.02 gate.** Energy 968 vs 1,756 nJ →

> **≈ 1.8× at matched median accuracy** — the first C2 figure produced by the
> declared metric with a matched pair actually inside the gate. Caveats: the CNN
> side is one seed; the SNN still needs 34× the parameters (160,018 vs 4,638);
> and the CNN can buy accuracy (0.768) that no swept SNN reaches at any price.

**Still unswept:** SNN hidden-layer sizes (capacity) and θ. The comparison is
now fair on the encoder and clock axes; capacity remains the CNN-only sweep.

---

## Prior record (superseded by §A)

> The accuracy figures in sections 1-10 are **within-session** scores produced
> under the removed split (§1.1). They are kept as the record of what was
> measured and withdrawn. §A supersedes them.

**Scope: subject 1, acquisitions 1–3.** DB8 has 12 subjects; this is one.

Every number is traceable to a file in `results/`. **Every energy figure is an
estimate** derived from operation counts and published per-operation energies —
no neuromorphic silicon was used at any point. The operation counts themselves
are now cross-checked at fixed point against the Loihi simulator (§6).

**The headline result is C2, and C1 — the project's intended novelty — is not
supported.** §5 gives the ablation that falsifies it. That outcome is reported
because the ablation was built to be capable of producing it.

---

## 1. Data

| | |
|---|---|
| source | `ninapro.hevs.ch/files/DB8/` — direct HTTP, no login, no licence gate |
| raw download | 2.25 GB (3 files), ~7 min, resumable |
| decimated cache | **345 MB (6.5× smaller)** |
| windows produced | 128,349 at 200 ms / 20 ms stride |
| **windows used in every reported run** | **4,000** (train 2,960 / val 353 / test 687) — *under the removed split, §1.1* |
| windows under the current split | train 93,180 / val 21,951 / test 13,218 available, budgeted per split |

NinaPro ships DB8 **upsampled to 2 kHz and synchronised**, erasing the rate
mismatch the research question is about. Step one decimates back to native rates.

The 128,349 window count is exact and derivable from the cached durations:
57,304 (A1) + 57,827 (A2) + 13,218 (A3). The **6.5×** decimation ratio corrects
an earlier claim of 20×; per file it is 1.00 GB → 154 MB.

### The rate mismatch, measured

222 ticks at 1111 Hz over a 200 ms window.

| modality | native rate | arrivals/window | duty cycle |
|---|---|---|---|
| emg | 1111 Hz | 222 | **1.000** |
| acc | 148 Hz | 29 | 0.131 |
| gyro | 148 Hz | 29 | 0.131 |
| mag | 74 Hz | 14 | **0.063** |

An exact LCM grid would need **164,428 Hz**, 148× the fastest sensor.

### 1.1 The split — the defect, and the fix

#### What produced the numbers in this file (removed)

Test was held out **by repetition (9, 10), pooled across all three
acquisitions**, with repetition 8 as validation — hardcoded in
`_prepare_from`, and overridden by no caller.

`configs/data.yaml` described a *different* protocol — `test_acquisition: 3`
with `val_repetitions: [9,10]` — and **none of `test_acquisition`,
`val_repetitions` or `fit_on` was read by any code path.** The two descriptions
sat in different files and disagreed for the life of the project.

The mechanism is worth stating precisely, because nothing about it looked wrong.
A1 and A2 contain repetitions 1–10; **A3 contains only repetitions 1 and 2.** A
filter selecting repetitions 9 and 10 therefore cannot match a single A3 window.
A3 matched neither the test filter nor the val filter, so it fell through into
training:

| split | n | A1 | A2 | A3 |
|---|---|---|---|---|
| train | 95,084 | 40,711 | 41,155 | **13,218 — all of it** |
| val | 11,314 | 5,631 | 5,683 | 0 |
| test | 21,951 | 10,962 | 10,989 | **0** |

So the held-out session was trained on, the repetitions the config labelled
*validation* produced the reported test score, and every accuracy figure in this
file is a **within-session** number.

#### Why that matters — measured, not assumed

Between DB8 acquisitions the armband comes off and goes back on. That is visible
in the data. A static accelerometer mean is gravity projected onto the sensor
axes and a static magnetometer mean is the ambient field in the sensor frame, so
both move if the band is repositioned — and both did, while EMG (zero-mean by
construction) did not:

| modality | mean shift, train σ (median / max) | std ratio A3 : A1+A2 |
|---|---|---|
| acc | **0.571 / 2.282** | 1.063 |
| mag | **0.750 / 2.146** | 1.033 |
| gyro | 0.014 / 0.056 | **1.601** |
| emg | 0.000 / 0.007 | 1.124 |
| glove | 0.125 / 1.088 | 0.903 |

A repetition-wise holdout keeps the electrodes exactly where they were. It
measures a strictly easier problem than the one a wearable device faces, and it
is not the problem `configs/data.yaml` claimed to be measuring.

#### What the code does now

```
test  = the whole of scope.test_acquisition (A3), 13,218 windows
train = A1 + A2, repetitions 0–8
val   = A1 + A2, repetitions 9 and 10
```

Both keys are read by `pipeline.resolve_split_protocol`, which has **no
defaults** — a missing key raises, because a silent default is how the config and
the code drifted apart in the first place. `MultiRateWindow` now carries its
`acquisition`, so the split can see session identity at all. The old
repetition-pooled path was deleted rather than kept behind a flag.

Consequences of the new protocol:

- Train/test overlap is now **structurally impossible**, not merely improbable:
  the two sides come from different files, so no window can share a sample with
  one on the other side at any stride. (The old file relied on the subsample
  spacing windows 640 ms apart.)
- Window budgets are now **per split**. Applied to the pooled list before
  splitting — as they were — a budget of 4,000 left the test set at ~400 windows,
  because its size was set by how large A3 happens to be relative to the corpus
  rather than by anything intentional. Training cost and evaluation size are now
  independent knobs.
- Every results JSON records a `split_protocol` block, and
  `06_energy_latency_report.py` refuses to call accuracies comparable when the
  SNN and CNN files disagree on it.
- ~10 windows per repetition-8→9 boundary straddle the train/val line (a 200 ms
  window at 20 ms stride). That is left in place rather than trimmed: it steers
  early stopping only, and removing it would be an experiment-logic change.

The normaliser and both spike encoders are fitted on **training windows only**,
unchanged.

Guarded by `tests/test_split_protocol.py` (12 tests), which reproduces the
original failure mode deliberately so the reason for acquisition-aware splitting
stays legible.

---

## 2. Accuracy — and the accuracy-matched operating points

| model | parameters | test mean R² | gap to SNN | inside 0.02 gate? |
|---|---|---|---|---|
| **SNN** (45 epochs) | 221,458 | **0.8221** | — | — |
| CNN ×0.15 | 15,239 | 0.7675 | 0.0546 | no |
| CNN ×0.18 | 19,969 | 0.8013 | 0.0208 | no (just outside) |
| **CNN ×0.20** | **23,268** | **0.8163** | **0.0058** | **yes** |
| **CNN ×0.25** | **32,178** | **0.8280** | **0.0059** | **yes** |
| **CNN ×0.35** | 54,967 | 0.8381 | 0.0160 | yes |
| CNN ×0.5 | 100,178 | 0.8446 | 0.0225 | no |
| CNN ×1 | 343,698 | 0.8598 | 0.0377 | no |
| CNN ×2 | 1,260,818 | 0.8616 | 0.0395 | no |

**Width lineage.** ×0.15/×0.25/×0.35 were trained to bracket the SNN; ×0.18/×0.20
were added later to bracket the *downsampled* SNN of §5, under the pre-registered
`cnn_baseline.yaml → capacity_matching` rule ("if the gap exceeds the tolerance,
sweep width_multiplier to find matched operating points on both sides"). All
widths share one recipe: `--epochs 12 --max-windows 4000`, same loop, same seed.

**Per-DOF R², which the mean hides.** 2 of 18 joints are weak: **DOF 8 at 0.489**
and **DOF 14 at 0.627**; the remaining 16 average ≈ 0.85. The CNN is weak on the
same DOF 8, which suggests intrinsic label noise on that joint rather than a
model failure. Full vector in `snn_training.json → test.r2_per_dof`.

**The uncomfortable part:** CNN ×0.25 reaches slightly *higher* accuracy with
**7× fewer parameters** (32k vs 221k). The SNN is not the more efficient learner;
the energy argument rests on arithmetic and sparsity, not model compactness.

RMSE 0.423 and MAE 0.279 are in **standardized units**, not degrees — targets are
z-scored by the training-set normaliser.

---

## 3. Energy — C2

`results/energy_latency.json`, from `06_energy_latency_report.py --max-windows 4000`,
counted over **the entire test split, n_predictions = 687**.

### SynOps per prediction

| term | value |
|---|---|
| hidden layers | 4.084 × 10⁵ |
| **encoders → first layer** | **1.121 × 10⁶** |
| **total** | **1.529 × 10⁶** |
| neuron updates (gated ticks excluded) | 1.261 × 10⁵ |

The encoder term is **2.74× the hidden term** — the largest single cost.

**Sample size.** An earlier version counted only 96 predictions (6 batches × 16),
which mattered because 73% of the energy is a data-dependent spike count. Widening
to all 687 moved the total **+0.45%** and the energy **+0.42%** (1,483.8 → 1,490.0
nJ). The figure was stable, not lucky.

### The result — a bracket, not a point

Both models costed at **45 nm CMOS**, datapath-only.

| model | R² | gap | energy/prediction | ratio |
|---|---|---|---|---|
| **SNN** | 0.8221 | — | **1,490 nJ** | — |
| **CNN ×0.20** | 0.8163 | 0.0058 | 6,612 nJ | **4.44×** |
| **CNN ×0.25** | 0.8280 | 0.0059 | 8,519 nJ | **5.72×** |
| CNN ×0.35 | 0.8381 | 0.0160 | 12,877 nJ | 8.64× |
| CNN ×0.18 | 0.8013 | 0.0208 | 5,942 nJ | withheld (4.0×) |
| CNN ×0.5 | 0.8446 | 0.0225 | 20,995 nJ | withheld (14.1×) |
| CNN ×1 | 0.8598 | 0.0377 | 57,818 nJ | withheld (38.8×) |
| CNN ×2 | 0.8616 | 0.0395 | 178,943 nJ | withheld (120.1×) |

**At matched accuracy the SNN uses 4.4×–5.7× less estimated energy.**

The range is the honest form of the answer. The SNN's accuracy sits almost exactly
*between* two matched CNNs — ×0.20 below it at a gap of 0.0058 and ×0.25 above it
at 0.0059, a difference of 0.0001. Neither is "the closest match" in any meaningful
sense, so quoting either alone selects a number rather than reports one. An earlier
draft quoted **5.7×** because ×0.20 had not yet been trained; a reviewer who trains
it obtains 4.44×.

### What the ratio decomposes into

**5.72× = 5.111× × 1.119×**, where 5.111 = E_MAC/E_AC (4.6 / 0.9 pJ) and 1.119 is
the op-count ratio (1,852,032 CNN MACs vs 1,655,552 SNN synops + updates).

**≈89% of the headline is that an accumulate is cheaper than a multiply-accumulate**
— a generic property of spiking arithmetic, not this project's contribution. Only
1.119× comes from operation counts. Any claim that the win "rests on multi-rate
encoding" is wrong, and §5 shows why directly.

### Four things that bound this

**Both models at one node.** Loihi is 14 nm and has no dense MAC datapath
(`e_mac_pj` is NaN by design). Costing the SNN on Loihi and the CNN at 45 nm and
dividing compares process nodes as much as architectures, and on these counts it
**flips the sign**. The Loihi figure (46,312 nJ) is a deployment anchor, never a
ratio numerator.

**The two constant sets measure different things.** Loihi's 23.6 pJ/synop is a
system-level silicon measurement (core, SRAM, routing); Horowitz's 0.9 pJ is a
bare adder. Hence the same network costs 31× more under Loihi constants.

**45 nm figures exclude memory,** which dominates on real hardware. Both models
are charged datapath-only for internal consistency, but that assumes similar
memory behaviour — and a sparse event-driven network and a dense convolution do
not have that.

**Encoder spike *generation* is not counted.** The Gaussian population-rate and
delta encoders run in the dataset, not in `model.forward`, so only the *injection*
cost appears. For IMU/EMG there is no native spiking sensor, so this is real
digital work charged to neither model. It is the sharpest remaining asymmetry in
the SNN's favour.

---

## 4. Latency — C3 is not supported

| model | algorithmic | software wall clock (median / p90) |
|---|---|---|
| SNN (multi-rate) | **200.0 ms** | 23.26 / 23.70 ms per sample |
| CNN ×0.25 | **200.0 ms** | **0.11 / 0.11 ms** per sample |

**Both models wait the same 200 ms of signal.** The SNN's 222 ticks × 0.900 ms
*span* the window; the CNN buffers the same window for one forward pass. There is
no asymmetry, and none was manufactured — `readout.py:40-44` averages the **last**
8 membrane voltages, so no valid SNN prediction exists before the window
completes, and `pipeline.py:163-171` builds the CNN's view from the
already-buffered window, so it needs no buffer the SNN avoids.

**So C3 fails at matched window length.** A latency advantage would require a
shorter window, an anytime readout, or real event-driven silicon — none of which
this design has. Establishing it is deferred to future work with hardware.

In software the CNN is **~212× faster**. This is expected and is not a hardware
statement: the SNN figure times a Python simulation of Loihi semantics, which is
faithful, not fast. Wall clock is never added to the algorithmic figure and never
presented as hardware latency. Both models were timed in one process on an
otherwise idle machine, cpu, batch 16, 8 batches, 2 warm-up discarded. An earlier
committed figure of 18.99 ms/sample was measured under different conditions and is
not comparable.

---

## 5. C1 — the rate-reconciliation ablation, and why it fails

`results/ablation_rates.json`, from `scripts/07` via `scripts/run_ablation_sweep.sh`,
aggregated by `scripts/08_aggregate_ablation.py`. **3 arms × 3 seeds**, 4,000
windows, 60 epochs, early-stopping patience 10, identical everywhere else.

| arm | n | test R² | est. energy nJ/pred | R² per MSynOp | neuron updates |
|---|---|---|---|---|---|
| **resample_common** (all → 1111 Hz) | 3 | **0.8250 ± 0.0069** | 2,251.3 ± 40.3 | 0.362 | 220,224 |
| **phase_accumulator** (proposed) | 3 | **0.8143 ± 0.0046** | 1,499.9 ± 16.8 | 0.529 | 126,144 |
| **downsample_common** (all → 74 Hz) | 3 | **0.8006 ± 0.0171** | 596.7 ± 6.4 | **1.235** | 14,880 |

Per-seed R²: phase 0.8196 / 0.8115 / 0.8118 · resample 0.8285 / 0.8293 / 0.8170 ·
downsample 0.8137 / 0.8069 / 0.7812.

### The verdict

Overlap rule (**descriptive, not a significance test** — n=3 supports none):
mean ± 1 SD across seeds, sample SD ddof=1; overlap → TIE.

- phase vs resample — **TIE** (Δ −0.0107; resample is *higher*)
- phase vs downsample — **TIE** (Δ +0.0137)
- resample vs downsample — **NO TIE** (Δ +0.0243)

**Multi-rate clocking beats upsampling-to-the-fastest-rate** (same accuracy,
1.50× less energy) **but loses to plain decimation to the slowest rate** (same
accuracy, **2.51× less energy, 2.34× better accuracy-per-SynOp**). C1 is
supported against the control the design argued against, and fails against the
control it did not emphasise.

### The sharper statement: multi-rate does not bend the curve

The three arms lie on a **straight line** in the accuracy–energy plane. The line
through the two controls, evaluated at phase_accumulator's energy budget, predicts
R² **0.8139**. It actually scores **0.8143** — **+0.0004, or 0.08 seed SD.** The
two segment slopes are 0.0151 and 0.0142 R² per 1000 nJ, effectively identical.

**Multi-rate encoding delivers exactly the accuracy its energy budget buys and
nothing more.** It is a point on a plain energy–accuracy tradeoff, not a method
that moves the frontier. This does not depend on the n=3 overlap statistics.

### A second operating point

The downsampled SNN has an almost exact accuracy match in the CNN sweep:

| | R² | gap | energy/pred | ratio |
|---|---|---|---|---|
| SNN, downsampled to 74 Hz | 0.8006 ± 0.0171 | — | **596.7 nJ** | — |
| CNN ×0.18 | 0.8013 | **0.0007** | 5,942 nJ | **9.96×** |

So the SNN's energy advantage **grows as accuracy is relaxed** — 4.4–5.7× at
R² ≈ 0.82, ~10× at R² ≈ 0.80 — because SNN cost falls faster than CNN cost along
the frontier. This is a *second, lower-accuracy* operating point, not a
replacement headline, and it compares a 3-seed SNN mean against a 1-seed CNN.

An earlier draft cited ~14× for a downsampled arm; that assumed it held R² 0.82.
It does not (0.8006), and the figure is withdrawn.

### Limitations of this ablation

- **4 of 9 runs hit the 60-epoch ceiling** without early-stopping (phase …802;
  resample …802 and …803; downsample …801), so those R² are lower bounds. This
  cuts *against* the proposal: `resample_common` had **two of three** at the
  ceiling, so the arm currently ahead on accuracy is the one most likely
  under-trained.
- **downsample's ±0.0171 spread is largely an early-stopping artefact** — seed
  …803 stopped at epoch 20 (R² 0.7812) while its siblings ran 54 and 60.
- **n=3 cannot resolve the 0.0137 gap.** Against a 0.0171 SD, ~24 seeds per arm
  would be needed for 80% power; at n=3 the t-statistic is 1.34. More seeds were
  not run because a +0.0137 R² advantage costing 2.5× the energy is a weak
  contribution even if established.
- Weight init is now seeded *before* model construction (`scripts/07`); `fit()`
  seeded only after, so earlier "seeds" varied initialisation uncontrolled.

**Harness consistency:** phase_accumulator seed 20260801 (snn.yaml's own seed)
scores **0.8196** against the headline **0.8221** — delta **−0.0025**, within the
0.02 tolerance. The re-run reproduces the published model.

---

## 6. Fixed-point cross-check in the Loihi simulator

`results/lava_crosscheck.json`. **Python 3.10.11, lava-nc 0.10.0, lava-dl 0.6.0**,
running natively on Windows (no WSL2). 687 windows × 222 ticks.

`verify_equivalence` compares per-layer spike counts, float32 PyTorch vs
fixed-point Lava, at relative tolerance 0.02. **It passes:**

| | torch fp32 | lava fixed | rel diff |
|---|---|---|---|
| **total** | **3,614,016** | **3,608,641** | **0.0015** |
| worst layer (emg_L1) | 463,516 | 461,172 | 0.0051 |

**The check is not vacuous.** Negative controls: an ungated graph fails 7 of 9
layers (rel diff 2.9–9.1) and 4-bit weights fail 8 of 9. Under the ungated
control the one layer that still passes is `emg` — correct, since its duty cycle
is 1.0 and gating is a no-op for it. Runs are bit-reproducible.

### Quantization delta

| | float32 | fixed point | delta |
|---|---|---|---|
| energy nJ/pred (45 nm) | 1,490.0 | **1,489.3** | **−0.047%** |
| mean R² active DOFs | 0.8207 | **0.8204** | **−0.00036** |

The fixed-point R² is *measured* from Lava's readout membrane potentials. Per-DOF
deltas are within ±0.0055 with mixed signs — noise, not systematic degradation.
Only hidden SynOps move; the encoder term and neuron updates are structurally
identical in both columns.

(The Lava harness measures the float32 model at R² 0.8207 against
`snn_training.json`'s 0.8221 — a 0.0014 difference from a separate evaluation
path, well inside the fairness tolerance but not the same number.)

### Two bugs this found

- `build_lava_network` passed **float** decays into a fixed-point model that casts
  to uint16, giving `du = dv = 0` — **no membrane leak at all**. Now converted to
  12-bit registers.
- Lava's `truncate_weights` computes `(w>>1)<<1`, so a plain int8 export would
  have silently zeroed the LSB of **50.3% of weights**, and that loss would have
  been misattributed to quantization error. Weights are exported as `2·q`.

### What this does and does not establish

It firms up **energy fidelity**: the operation counts behind 1,490 nJ are no
longer float32 proxies. It establishes **nothing about latency** — the 962 s the
simulation took measures this laptop, and the 200 ms algorithmic figure comes from
the clock grid alone. **No physical neuromorphic chip was involved**; this is
Lava's CPU simulation of Loihi-1 semantics.

**The gating caveat, which bounds C1's energy mechanism.** The branch gating the
energy saving depends on is an *idealisation of an event-driven substrate*. Real
Loihi-1 updates every compartment every timestep, and stock Lava LIF cannot hold
state — gating required a custom Process. So the 126,144-vs-220,224 neuron-update
saving would **not** be realized on Loihi-1 silicon as specified. Charging all
220,224 updates gives 1,574.7 nJ and a bracket of **4.2×–5.4×** instead of
4.4×–5.7×. The change is small, which again shows the headline is dominated by
accumulate-vs-MAC arithmetic rather than by gating.

---

## 7. Claim status

**Superseded by §A.** The verdicts below were reached under the removed split.
§A re-establishes them cross-session; the table here records what changed.

| claim | prior verdict | **after re-measurement (§A)** |
|---|---|---|
| **C1** rate reconciliation | NOT SUPPORTED | **Unchanged — NOT SUPPORTED.** §A.5 sharpens why: the SNN's efficiency comes from delta-coding EMG, not from multi-rate clocking. On EMG alone the advantage is 5.18×; adding the IMU's population code takes it to 1.22×. The mechanism that works was never the one C1 claimed. |
| **C2** lower energy | SUPPORTED, 4.4×–5.7× | **SUPPORTED AT 1.22×** (§A.3). One matched point (CNN ×0.06), no bracket, one subject, estimated. The SNN needs **47.7× more parameters** to tie. One width lower the ratio is 0.89× and the CNN is cheaper. |
| **C3** lower latency | NOT SUPPORTED | **Unchanged.** 200.0 ms algorithmic for both at matched window length. Needs silicon. |
| **the project's actual goal** — higher accuracy at lower energy | — | **NOT ACHIEVED.** §A.7. A CNN using only the IMU (0.6743) beats the full SNN (0.5544) using every sensor, at 47.7× fewer parameters at matched accuracy. |

**Two findings did survive, and neither is about the architecture:**

1. **Protocol (§A.2).** Within-session evaluation reports ~0.85 where the same
   weights score ~0.10 cross-session, and ~0.55–0.69 with a brief calibration.
   Demonstrated on two architectures, so it is a property of the problem.
2. **Sensors (§A.5).** The IMU carries the signal; EMG adds ~0.02 R² on top of
   it. Dropping the EMG electrodes removes the component that needs skin
   contact, gel and careful placement, at almost no accuracy cost.

**The comparison is not yet fair to the SNN** (§A.8): the CNN has been swept
across 13 widths, the SNN across none, and its encoder knobs have never been
swept at all. "An untuned SNN lost to a tuned CNN" is the accurate statement.

---

## 8. Verification

**77 tests passing** (20, + 18 in `tests/test_split_protocol.py` guarding the
split protocol, window budget and calibration protocol, + 7 in
`tests/test_checkpoint_resume.py` guarding crash recovery, + 16 in
`tests/test_scripts_are_runnable.py` checking every script parses and still
declares the flags its callers pass). The §1.1 defect and the defect-17 budget
truncation are both reproduced deliberately. Independently
verified this round: SynOps layer pairing;
CUBA-LIF matches Loihi semantics; state reset between batches; normaliser and
encoders fitted on training windows only; the 128,349 window count; and — across
two independently written scripts — the encoder SynOps (1,121,016.3) and neuron
updates (126,144) agree **to the digit**, as deterministic terms should.

---

## 9. What earlier drafts got wrong

| # | defect | effect |
|---|---|---|
| 1 | energy script crashed on `EnergyResult.energy_nj` and `.eval()` on a lambda | every energy/latency number was unsourced |
| 2 | encoder → first-layer SynOps never counted | synaptic cost understated 2.74× |
| 3 | SNN costed on Loihi, CNN at 45 nm, then divided | flipped the sign of C2 |
| 4 | counter charged gated ticks | C1's saving appeared in no reported number |
| 5 | `readout_macs / n_predictions` when already per-prediction | 96× understated and double-counted |
| 6 | ablation used `clock.strategy = "uniform"`, not a valid strategy | both controls raised |
| 7 | rate encoder given a 148 Hz ceiling for the 74 Hz magnetometer | mag spikes roughly doubled |
| 8 | latency added the window to the ticks spanning it | 399.8 → 200.0 ms |
| 9 | energy report defaulted to 1,000 windows; training used 4,000 | mismatched encoder calibration |
| 10 | energy counted over 96 predictions, not the test set | 73% of energy rested on 96 windows (moved 0.42% once fixed) |
| 11 | **"5.7×" quoted before ×0.20 existed** | headline was a point where a bracket was warranted |
| 12 | **"~14×" for the downsampled arm assumed it held R² 0.82** | it holds 0.8006; figure withdrawn |
| 13 | **weight init unseeded** — `fit()` seeded after model construction | "seeds" varied initialisation uncontrolled |
| 14 | **`build_lava_network` passed float decays to a fixed-point model** | `du = dv = 0`; no membrane leak in the Lava graph |
| 15 | decimation reported as 20×; encoder/hidden as 2.24×; RMSE as degrees | actually 6.5×, 2.74×, standardized units |
| 16 | **`data.yaml`'s split protocol read by nothing; A3 trained on** | reported R² was a within-session score (§1.1) |
| 17 | **window budget was a truncated stride, so it sampled a prefix** | at the 4,000 budget every run used, the last 1,202 training windows (1.3%) were unreachable; at the 36,000 and 72,000 budgets proposed for the full run, **22.7%** |
| 18 | **`fit()` held the best model in RAM until it returned** | a crash at hour 50 of a 65-hour run left nothing to resume from |
| 19 | **script 03 seeded after model construction; script 07 seeds before** | the headline run and the ablation's `phase_accumulator` arm were not the same experiment (0.8221 vs 0.8196) |
| 20 | **a patch shipped three scripts that did not parse** | all 45 tests were green; none touched `scripts/`. Found when a multi-hour run died on its first line of work. Guarded by `tests/test_scripts_are_runnable.py` |
| 21 | **"energy should be stable" was argued from the EMG delta threshold** | EMG is 32 of 1,184 input units — the argument covered 2.7% of a pathway carrying 76% of the SynOps. The conclusion held; §A.2 replaces the reasoning with a measurement |
| 22 | **the SNN was never capacity- or encoder-swept while the CNN was** | §A.8. Not a coding defect but a methodological one, and it biases the headline comparison |

Defects 16–19 are fixed in code but **not yet in the numbers** — every figure in
this file predates them and is stale until the pipeline is re-run. See the banner
at the top.

**On 17.** `subsample` used `windows[::n // budget][:budget]`, which spans the
whole split only when the budget happens to divide it. It is now `i * n // budget`
— one pick per equal-sized bin, which always spans and never repeats a window.
The effect on the reported 4,000-window runs was small (1.3% of the tail, and
those numbers are stale regardless); the reason it is listed is that the budgets
under consideration for the full-scale run would have dropped 22.7%, and not a
random 22.7% — windows are ordered by acquisition, so it was the final session's
last repetitions. Guarded by `test_subsample_spans_the_whole_split_at_every_budget`,
which fails against the old implementation at 6 of 10 budgets.

**On 19.** With the seeding order matched, `scripts/03` and the ablation's
`phase_accumulator` arm now return **bit-identical test R²** on the same seed and
budget (verified end to end: both −0.1604 on a 300-window / 2-epoch smoke run).
Script 03 can therefore serve as one seed of that arm rather than duplicating it.

**Still outstanding:** `spike_rate_penalty` (`train/loops.py:38-54`) builds a tensor
from Python floats and carries **no gradient**, so the accuracy–energy frontier
knob is dead code and the reported sparsity is natural, untuned. The last
acc/gyro/mag sample of each window is dropped by a floor/round mismatch. Encoder
spike *generation* is uncounted for both models (§3).

---

## 10. Reproducing

```powershell
$py = "..\.venv311\Scripts\python.exe"
& $py scripts\00_download_db8.py
& $py scripts\01_decimate_cache.py
& $py scripts\02_encode_preview.py
& $py scripts\03_train_snn.py --max-windows 4000 --epochs 45
& $py scripts\04_train_cnn.py --max-windows 4000 --epochs 12 `
      --width-sweep 0.15 0.18 0.2 0.25 0.35 0.5 1.0 2.0
& $py scripts\06_energy_latency_report.py --max-windows 4000
& bash scripts/run_ablation_sweep.sh          # 3 arms x 3 seeds, ~5 h
& $py scripts\08_aggregate_ablation.py
& $py -m pytest tests\ -q                     # 20 passing

# fixed-point cross-check, Python 3.10 only
& ..\.venv310\Scripts\python.exe scripts\05_run_lava_sim.py --n-ticks 222
```

`--max-windows` must match between training and the energy report: it selects the
window subsample, which sets the train split, which sets the encoder calibration
the SynOps are counted from.

**Runtime note.** The SNN forward is a 222-tick Python loop over ~9 small layers,
so it is bound by per-operation dispatch, not arithmetic: ~56 windows/s on one CPU
thread, ~50 on sixteen, ~34 on an RTX 4060 (CUDA loses — ~2,000 sequential tiny
kernels per forward are launch-bound). Throughput is flat in thread count and
linear in process count, so the ablation runs as nine single-threaded processes in
parallel rather than on the GPU.
