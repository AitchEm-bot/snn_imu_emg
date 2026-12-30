# Experiments — the ledger

> **Note, 30 December 2026.** Dated lab record. For current figures use the
> [README](../README.md).

One row per experiment: the question it asked, what it found, in a sentence.
Kept current. Findings marked **?** have not been run. Details and provenance in
`RESULTS.md` (§A for everything from #5 on); the reasoning behind the order in
`DIRECTIONS.md`.

All accuracy is R² on held-out data, subject 1 unless stated. All energy is
**estimated from published per-operation constants, never measured on
neuromorphic silicon.**

**The research question every row is an instance of** (`VALIDATION.md` §0):
*Which design factors govern the accuracy and estimated energy cost of EMG+IMU
finger-kinematics regression when it must generalise across sessions — and does
a spiking architecture change the trade-off between them?* Factors: evaluation
protocol & calibration (5, 6, 7, 12), architecture (2, 9, 11, 12b, 14), temporal
encoding (1, 14), sensor set (10, 13), training data (8, 16).

## Done

| # | Experiment | Research question | Finding | In a sentence |
|---|---|---|---|---|
| 1 | **C1 rate ablation** (3 arms × 3 seeds) | Does clocking each sensor at its own rate beat resampling everything to one rate? | **No.** Multi-rate sits exactly on the line between its two controls; 74 Hz decimation matches it at 2.5× less energy. | The novelty doesn't bend the accuracy–energy curve. |
| 2 | **C2 energy at matched accuracy** | Does the SNN use less energy than an equally accurate CNN? | 4.4×–5.7× — **withdrawn**, see #9. | Looked good under a broken test. |
| 3 | **C3 latency** | Is the SNN faster to respond? | **No.** Both wait the same 200 ms window. | No structural asymmetry exists in the code. |
| 4 | **Loihi fixed-point cross-check** | Do the op counts survive hardware-faithful arithmetic? | **Yes**, −0.047%. | The counting is right; the conclusions drawn from it weren't. |
| 5 | **Cross-session probe** (split fix) | What does accuracy look like on a session the model never saw? | **0.85 → 0.10**, both architectures. | Every prior accuracy number was within-session. |
| 6 | **Encoder range check** | Is the SNN's encoder blind on the new session? | **No** — activation drops only 1.4–2.3%. | The problem isn't the front end. |
| 7 | **Calibration protocol** | Is the collapse a calibration problem or a transfer problem? | **Calibration.** Re-centring on a held-out slice recovers 0.10 → 0.55–0.69. | The shift is first-order; a few seconds on don fixes most of it. |
| 8 | **Learning curve** (1k–16k windows, both protocols) | Does more training data buy cross-session accuracy? | **No.** 16× more data moves it ≤0.08; optimum 8,000. | Window count is not the bottleneck. |
| 9 | **Small-width CNN sweep + energy** | Is there an accuracy-matched CNN, and what's the real ratio? | **CNN ×0.06** (4,638 params) matches; **1.22×**, one seed. | The SNN needs 47× the parameters to tie and barely wins on energy. |
| 10 | **Modality ablation + energy** | Which sensors carry the signal? | **IMU.** Dropping EMG costs 0.02; dropping IMU costs 0.21. SNN is 5.18× on EMG alone, 1.22× with IMU. | Spiking suits sparse EMG; dense IMU erases the advantage — and IMU is what you need. |

## Next  *(11–13 now done; rows kept in place for numbering)*

| # | Experiment | Research question | Finding | Cost |
|---|---|---|---|---|
| 11 | **Ridge regression baseline** | Does a linear model on standard windowed features get close to the nets? | **No — 0.39–0.44 calibrated** vs CNN 0.69; but at ~30× less energy (~20–50 nJ). Modality order flips: ridge prefers EMG, nets prefer IMU. | The nets earn +0.25–0.30; the linear decoder is the low-energy frontier point. |
| 12 | **Target-recentring check** | How much of the calibrated recovery comes from re-zeroing the glove labels rather than the inputs? | **73% of the *mean* recovery, 1% of the *median*.** Glove-less device: mean ~0.18–0.36, median ~0.65–0.80. | Quote the median. C2's matched pair moves with the metric (1.2×–2.6×); fix the gate metric before quoting again. |
| 12b | **C2 re-match on a declared metric** (median, inputs-only, gate 0.02) | Once the metric is fixed in advance, is there a matched pair? | **No CNN inside the gate.** Bracket ×0.06 (1.22×) – ×0.15 (3.34×). Calibrated-both for continuity: ×0.10 → 1.93×. | C2 is a bracket, 1.2×–3.3×, not a number — and one seed. |
| 13 | **IMU sensor-count ablation** (16 → 8 → 4 → 2 → 1) | How few IMUs are enough? | **8 keeps ~all** (−0.04); 4 costs 0.17; 2 and 1 collapse to ~0 (pre-declared positions). | Half the sensors for 5% of the accuracy; below that, placement matters and is unoptimised. |
| 14 | **SNN fair sweeps** (`n_fields` × base rate × 3 seeds) | Does the SNN close the gap when tuned as thoroughly as the CNN was? | **Energy yes, accuracy no.** f4@1111 = default accuracy at 2/3 energy (968 nJ) → matched pair inside the gate at last: **≈1.8×** vs CNN ×0.06. Ceiling unchanged (≤0.65 vs CNN 0.77); 74 Hz costs ~0.08 cross-session, contradicting the within-session C1 ablation. | Capacity and θ still unswept. |
| 15 | **Anytime readout** | Can the SNN predict *before* the 200 ms window ends? | **?** — the one latency claim a CNN can't make | ~1 day |
| 16 | **Validation campaign: 12 subjects** incl. amputees 11 & 12 | Which factor governs, at n = 12? Do #7, #9, #10, #14 hold across people, and does cross-subject data raise accuracy? | **DONE** (`RESULTS.md` §B). Energy **6.51× median** (floor 1.68×) — #14's ≈1.8× was a single-seed CNN. **Ceiling claim dead** (SNN reaches best CNN in 3/12). **#10 inverted: EMG-only ≥ full, and for amputees every IMU model is negative while EMG-only is worth +0.63.** #1 rehabilitated cross-session. **Cross-subject fails: −0.41.** | ~270 h on Colab, 2026-09-04 → 09-20 |
| 17 | **Synergy target** (2–4 components instead of 18 joints) | What accuracy is reachable on what a hand can actually execute? | **?** — *declared as a different question, not a rescue* | ~1 day |
| 18 | **EMG-only SNN** (V7) | Does the SNN's energy edge grow on sparse input, as A.5's 5.18x implied? | **NO — H1 refuted.** 3.37x vs 6.51x full-sensor, reversing in 2/10 subjects. Dropping the IMU saves the CNN 6.1x and the SNN only 1.9x: the SNN shed its rarely-firing IMU branches (29/29/14 arrivals) and kept the EMG branch that fires all 222 ticks. **But H2 held** — EMG-only is the only SNN config with positive amputee accuracy (+0.30). | Colab, 2026-09-22 |

**Order:** 11–13 done on the laptop (2026-08-22); 14 on the laptop (2026-08-23);
**16 complete on Colab (2026-09-20) and it supersedes the n = 1 answers above —
where this table and `RESULTS.md` §B disagree, §B wins.** 15 and 17 depend on
which paper is being written (`DIRECTIONS.md` §8); note that 16's amputee
sensor result makes an EMG-only follow-up the strongest available next
experiment.
