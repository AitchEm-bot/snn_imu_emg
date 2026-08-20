# Results — Multi-Rate SNN on NinaPro DB8

> ## ⚠ EVERY NUMBER BELOW IS STALE
>
> They were produced under a **train/test split that has since been removed as a
> bug** (see §1.1). That split held out repetitions 9–10 pooled across all three
> acquisitions, which meant acquisition 3 — DB8's designated held-out session —
> was **trained on**, and the reported accuracy was a *within-session* score.
>
> The code now holds out acquisition 3 as whole-session test, per
> `configs/data.yaml`. **The old protocol is gone and these numbers are no longer
> reproducible by any code path in this repository.** They are retained only as a
> record of what was measured, and will be overwritten when the pipeline is
> re-run.
>
> **What to expect on re-run.** Accuracy will fall, by an unknown amount: A3
> carries a sensor-placement shift that the old test set did not (acc and mag
> channel means move by up to ~2 training σ, §1.1). **Energy should be roughly
> stable, and that is now measured rather than argued:** with the encoders fitted
> on A1+A2, mean peak receptive-field activation on A3 falls only 1.5% (acc),
> 1.4% (gyro) and 2.3% (mag), and it is activation that sets the spike rate. An
> earlier draft of this banner justified the same conclusion from the EMG delta
> threshold (4.1% different between sessions) — but EMG is 32 of 1,184 input
> units, so that argument covered 2.7% of the pathway that carries 73% of the
> SynOps. The conclusion held; the reasoning did not.
>
> The encoders do **not** degrade uniformly, and the exception belongs in
> limitations: **3 of 48 magnetometer channels have >50% of A3 outside their
> tiled range** (worst 83%), plus one accelerometer channel at 73%. Those
> channels are substantially blind on the held-out session. Magnetometer carries
> the least information about finger angle, so this is survivable — but it is not
> nothing, and it should be stated rather than discovered by a reviewer.
>
> The fairness gate is an *accuracy* gate, so which CNN width counts as
> accuracy-matched may change, and with it the 4.4×–5.7× bracket.
>
> Do not quote anything from this file without that caveat attached.

---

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

**All three verdicts are provisional on the removed split (§1.1) and must be
re-established under the held-out-acquisition protocol.** C1 and C3 rest on
comparisons *within* one protocol — multi-rate against its controls, SNN latency
against CNN latency — so a split change moves both sides together and they are
unlikely to flip. C2 is the exposed one: it depends on the accuracy-matching
gate, and the matched CNN width may differ once accuracy is remeasured
cross-session.

| claim | status |
|---|---|
| **C1** rate reconciliation | **NOT SUPPORTED.** Mechanism verified (gating is real, and exact in the reported counts), but on the accuracy-per-joule plane 74 Hz decimation matches multi-rate clocking at 2.51× less energy, and multi-rate sits on the controls' accuracy–energy line to within 0.08 seed SD. It does beat upsampling-to-1111 Hz. |
| **C2** lower energy | **SUPPORTED: 4.4×–5.7× at matched accuracy** (45 nm, datapath-only, estimated), bracketed by CNN ×0.20 and ×0.25; ~9.96× at the lower-accuracy downsampled point. Cross-checked at fixed point (−0.047%). ~89% of it is generic accumulate-vs-MAC arithmetic. |
| **C3** lower latency | **NOT SUPPORTED.** 200.0 ms algorithmic for both models at matched window length; ~212× slower in software simulation. Deferred to future work with silicon. |

---

## 8. Verification

**40 tests passing** (20, + 13 in `tests/test_split_protocol.py` guarding the
split protocol and window budget, + 7 in `tests/test_checkpoint_resume.py`
guarding crash recovery). The §1.1 defect and the defect-17 budget truncation are
both reproduced deliberately. Independently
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
