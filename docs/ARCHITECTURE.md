# Architecture — Multi-Rate Spiking Neural Network for IMU + EMG Fusion

> **Note, 30 December 2026.** Read this for how the design works. The outcomes it
> quotes, such as 4.4×–5.7×, come from an early single-person test and were later
> replaced. For current figures use the [README](../README.md).

> **Research question.** Can a spiking neural network with modality-specific spike
> encoders reconcile the mismatched sampling rates of IMU and EMG, and does it achieve
> lower energy and latency than standard AI when deployed on neuromorphic hardware for
> assistive robot control?

---

## 1. The claim, decomposed

The question bundles three separable claims. Keep them separate in the paper, because
they need different evidence and they fail independently.

| # | Claim | Evidence needed | Falsifiable by | **Outcome** |
|---|-------|-----------------|----------------|-------------|
| C1 | Modality-specific spike encoders **reconcile** mismatched sampling rates | SNN trained on natively-sampled multi-rate streams matches or beats an SNN trained on a common-rate resampled version | Resampling-to-common-rate does just as well | **NOT SUPPORTED** |
| C2 | The SNN uses **less energy** than standard AI | SynOps × E_AC vs MACs × E_MAC, at matched task accuracy | Energy advantage vanishes once accuracy is matched | **SUPPORTED, 4.4×–5.7×** |
| C3 | The SNN has **lower latency** | End-to-end time from first input sample to 18-DOF prediction | CNN with a short window is faster | **NOT SUPPORTED** |

**C1 was the intended novelty, and the ablation falsified it.** Decimating every
stream to the slowest rate (74 Hz) matches multi-rate clocking on accuracy at
2.51× less estimated energy; multi-rate sits on the controls' accuracy–energy
line to within 0.08 seed SD. See §4.3 and `RESULTS.md §5`. C3 fails too: both
architectures wait the same 200 ms window (§8). **C2 is what survives**, and §7
is written to make it survive scrutiny.

The design below is described as built. Where a section states a rationale the
results later contradicted, the contradiction is noted inline rather than the
rationale being quietly deleted.

---

## 2. Dataset: NinaPro DB8

Source: <https://ninapro.hevs.ch/instructions/DB8.html>

**Download is direct HTTP — no login, no registration, no license click-through.**
Files live at `https://ninapro.hevs.ch/files/DB8/S{n}_E1_A{k}.mat` for
`n ∈ 1..12`, `k ∈ 1..3`. Verified: server supports HTTP range requests
(`206 Partial Content`), so `scripts/00_download_db8.py` resumes on interruption.

### 2.1 What is actually in the files

12 subjects: S1–S10 able-bodied, S11–S12 right transradial amputees. Three acquisitions
per subject (A1, A2 = 10 repetitions each; A3 = 2 repetitions, designated test set).
9 movements + rest, recorded bilaterally-mirrored.

**A3 is held out whole, and the repetition numbering is why that has to be
explicit.** A3 numbers its two repetitions 1 and 2, so any split expressed as
"hold out repetitions 9–10" silently sweeps every A3 window into *training* — it
matches neither the test nor the validation filter. The project shipped that bug;
`RESULTS.md §1.1` documents it and the measured sensor-placement shift between
A1/A2 and A3 that makes the distinction matter. Splits are now expressed on
acquisition (`pipeline.resolve_split_protocol`, read from
`configs/data.yaml → scope.test_acquisition`).

| Variable | Columns | **Native rate** | Sensor |
|----------|---------|-----------------|--------|
| `emg` | 16 | **1111 Hz** | Delsys Trigno IM, double-differential |
| `acc` | 48 (16×3) | **148 Hz** | Trigno IM accelerometer |
| `gyro` | 48 (16×3) | **148 Hz** | Trigno IM gyroscope |
| `mag` | 48 (16×3) | **74 Hz** | Trigno IM magnetometer |
| `glove` | 18 | **100 Hz** | CyberGlove II, 18-DOF — **prediction target** |
| `stimulus` / `restimulus` | 1 / 1 | — | movement label (prompted / relabelled) |
| `repetition` / `rerepetition` | 1 / 1 | — | repetition index |

### 2.2 The critical fact

**NinaPro ships DB8 with every channel upsampled to 2 kHz and time-synchronised.**
That is why each `.mat` is ~1.0 GB (36 files ≈ 36 GB total) — 182 columns × 2000 Hz of
mostly interpolated values.

The rate mismatch that the research question is about **has already been erased in the
distributed files**. Step one of the pipeline is therefore not "downsampling" in the
usual sense — it is *decimating each modality back to its native rate* to restore the
mismatch we intend to study. Without this step there is no research question.

Post-decimation, one file drops from ~1.0 GB to **~154 MB** (float32) — a **6.5×**
reduction, 2.25 GB → 345 MB across subject 1. (Earlier drafts claimed ~50 MB and
"20× smaller"; both were wrong.)

### 2.3 Chosen input streams

Per project decision: **EMG + ACC + GYRO + MAG** — four streams, rate spread
**1111 : 148 : 148 : 74 ≈ 15 : 2 : 2 : 1**.

(The original brief said three streams. Four is strictly better for C1: the magnetometer
costs nothing — it is in the same file — and widens the rate spread from 7.5× to 15×,
which makes the reconciliation claim harder to dismiss as a rounding artifact. The
pipeline is written stream-count-agnostic; dropping `mag` is a one-line config change.)

`glove` (100 Hz, 18 DOF) is the **regression target**, not an input.

---

## 3. Pipeline overview

```
ninapro.hevs.ch                                                   [~1 GB/file]
      │  scripts/00_download_db8.py  (resumable, range requests)
      ▼
  data/raw/S{n}_E1_A{k}.mat            2 kHz × 182 cols, float64
      │  scripts/01_decimate_cache.py  (polyphase anti-aliased resample)
      ▼
  data/interim/S{n}_A{k}.npz           NATIVE rates, float32    [~154 MB/file]
      │   emg  1111 Hz    acc  148 Hz    gyro 148 Hz
      │   mag    74 Hz    glove 100 Hz (target)
      │
      │  sie.data.windows  →  sie.data.dataset
      ▼
  multi-rate windows      each modality keeps its own sample count per window
      │
      ├─── EMG  ──▶ delta / send-on-delta encoder ────┐
      ├─── ACC  ──▶ population rate encoder ──────────┤
      ├─── GYRO ──▶ population rate encoder ──────────┤   sie.encoding
      └─── MAG  ──▶ population rate encoder ──────────┘
                                                      │
                          sie.encoding.clock ─────────┤  phase accumulators
                          merge onto ONE simulation tick grid
                                                      ▼
                      ┌───────────────────────────────────────┐
                      │  LAVA  (simulates Loihi, CPU backend)  │
                      │                                       │
                      │   branch_emg  ─┐                      │
                      │   branch_acc  ─┤                      │
                      │   branch_gyr  ─┼─▶ fusion ─▶ readout ─┼──▶ 18-DOF
                      │   branch_mag  ─┘                      │    glove
                      └───────────────────────────────────────┘
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
          sie.metrics.synops                        sie.metrics.latency
          SynOps → energy (pJ)                      t_in → t_out (ms)
                    │                                       │
                    └──────────── compared against ─────────┘
                                        │
                              CNN baseline (MACs → energy)
```

---

## 4. The rate-reconciliation mechanism (claim C1)

This is the core contribution and needs to be stated precisely.

### 4.1 Why it is hard

Lava — like any clocked SNN simulator — advances in discrete timesteps. Four streams at
1111, 148, 148 and 74 Hz have no practical common tick: `1111 = 11 × 101` and
`148 = 4 × 37`, so `lcm(1111, 148, 74) = 164,428`. A least-common-multiple grid would
run the simulation 148× faster than the fastest sensor, which destroys the energy claim
outright (idle ticks still cost neuron updates).

### 4.2 Three candidate strategies

`configs/encoders.yaml → clock.strategy`

| Strategy | Mechanism | Verdict |
|----------|-----------|---------|
| `lcm` | Exact least-common-multiple tick grid | **Rejected** — 164 kHz tick, computationally absurd, kills C2 |
| `resample_common` | Resample every stream to one rate (e.g. all → 148 Hz or all → 1111 Hz) | **This is the baseline we argue against.** Implemented deliberately, as the control condition for C1 |
| `phase_accumulator` | One base tick at the *fastest native rate* (1111 Hz). Each slower encoder holds a fractional phase accumulator and emits on the tick where its own sample period elapses. | **Default.** No interpolation, no invented samples, no idle high-rate grid |

### 4.3 Phase accumulator, concretely

Base tick `f_base = 1111 Hz`, so `dt = 0.9 ms`.

```
for each modality m with native rate f_m:
    step_m = f_base / f_m          # EMG 1.000, ACC 7.507, GYRO 7.507, MAG 15.01
    phase_m = 0.0
    for tick in range(T):
        phase_m += 1.0
        if phase_m >= step_m:
            phase_m -= step_m
            emit spikes for the next real sample of m   # a real, measured sample
        else:
            emit nothing                                # silence, not interpolation
```

The point: **a slow modality is silent between its own samples.** It does not emit
zeros, it does not emit held-last-value, it emits *nothing* — which in an event-driven
network costs nothing. That is precisely why an SNN can natively host mismatched rates
and a synchronous CNN cannot. This is the C1 argument in one sentence, and it is also
the mechanism that makes C2 true rather than coincidental.

**Ablation for C1** (`scripts/07_ablation_rates.py`):

1. `phase_accumulator` @ native rates ← proposed
2. `resample_common` @ 1111 Hz (upsample slow streams) ← wastes energy on fake samples
3. `resample_common` @ 74 Hz (downsample fast streams) ← destroys EMG information
4. EMG-only, IMU-only ← is fusion earning its keep? *(not run)*

If (1) does not beat (2) and (3) on the accuracy-per-joule plane, C1 is not supported.
Report that outcome honestly; it is still a publishable negative result on a claim the
field asserts more often than it tests.

### 4.4 The ablation was run, and C1 is not supported

3 arms × 3 seeds, 4,000 windows, 60 epochs / patience 10 (`RESULTS.md §5`):

| arm | test R² | est. energy nJ/pred | R² per MSynOp |
|---|---|---|---|
| resample_common (1111 Hz) | 0.8250 ± 0.0069 | 2,251.3 | 0.362 |
| **phase_accumulator** | **0.8143 ± 0.0046** | **1,499.9** | **0.529** |
| downsample_common (74 Hz) | 0.8006 ± 0.0171 | 596.7 | **1.235** |

Arm (1) beats (2) — same accuracy, 1.50× less energy — so the argument in §4.2
against upsampling holds. But it **loses to (3)**: 74 Hz decimation matches its
accuracy (bands overlap) at **2.51× less energy** and 2.34× better
accuracy-per-SynOp.

**The prediction in §4.3 that downsampling "destroys EMG information" is not
borne out at this task and window length.** Losing EMG bandwidth costs ~0.014
mean R², which the energy saving more than pays for.

More decisive than the overlap test: the three arms lie on a straight line in the
accuracy–energy plane. Interpolating the two controls at phase_accumulator's
energy budget predicts R² 0.8139; it scores 0.8143 — **+0.0004, or 0.08 seed SD**.
Multi-rate encoding buys exactly the accuracy its energy budget buys and does not
move the frontier.

---

## 5. Modality-specific spike encoders

`src/sie/encoding/`. Every encoder implements `SpikeEncoder` (`base.py`): given a real
valued array `[n_samples, n_channels]` at that modality's native rate, return a sparse
spike train. All encoders are **stateful and causal** — no lookahead — so the same code
path is valid for offline training and for streaming inference.

### 5.1 EMG → `delta.py` (send-on-delta / threshold crossing)

This is the "if passed threshold" step from the project brief.

EMG is high-rate, high-bandwidth, roughly zero-mean and bursty. Delta modulation is the
natural fit: emit a spike only when the signal has moved by more than `θ` since the last
spike. Two spike channels per input channel (ON for rising, OFF for falling).

```
if x[t] - x_ref > +θ:   emit ON  ; x_ref += θ
if x[t] - x_ref < -θ:   emit OFF ; x_ref -= θ
```

`θ` is set per channel from a percentile of the training-set rectified amplitude
(`theta_percentile`, default 90) so that a target mean firing rate is hit. **This knob
directly controls the energy result** — a lower `θ` means more spikes, more SynOps, more
joules, and usually better accuracy. Sweep it and report the whole accuracy–energy
curve, not one point. A single cherry-picked `θ` is the most common way neuromorphic
energy claims get inflated.

### 5.2 ACC / GYRO / MAG → `rate.py` (population rate coding)

IMU channels are low-rate, slowly-varying, and carry information in *absolute value*
(limb orientation), which delta coding discards. Each channel is projected onto `k`
Gaussian receptive fields tiling its training-range; the field nearest the current value
fires fastest. Default `k = 8`, so 48 acc channels → 384 spike inputs.

`temporal.py` provides time-to-first-spike as an alternative for a fixed spike budget —
useful if the energy result needs a harder cap.

### 5.3 Encoder ablation

Swapping encoders across modalities (delta on IMU, rate on EMG) is the control that
shows *modality-specific* encoding matters, not merely *having* an encoder. Without this
ablation the word "modality-specific" in the title is unearned.

---

## 6. Network, target, and baseline

### 6.1 SNN (`src/sie/models/`)

Built with **lava-dl SLAYER** (surrogate-gradient BPTT over CUBA-LIF neurons), then
exported to a **Lava** process graph for simulation. Training and deployment are
deliberately separate: SLAYER trains on PyTorch tensors, Lava runs the resulting network
under hardware-faithful semantics.

```
branch_emg :  32 ch delta   → LIF 256 → LIF 128 ─┐
branch_acc : 384 pop units  → LIF 128 → LIF  64 ─┤
branch_gyr : 384 pop units  → LIF 128 → LIF  64 ─┼─▶ concat ─▶ LIF 128 ─▶ readout(18)
branch_mag : 384 pop units  → LIF  64 → LIF  32 ─┘
```

Branches run **asynchronously**: a branch only integrates on ticks where its modality
actually emitted. Fusion is a shared LIF layer that accumulates whatever arrives.

**Readout for regression.** Spike-count readout is too coarse for continuous 18-DOF
kinematics. The readout layer is a non-spiking leaky integrator (`readout.py`) whose
membrane potential is read directly as the joint-angle vector — standard practice for
SLAYER regression, and it keeps the output continuous without an extra decoding stage.

### 6.2 Target

**18-DOF CyberGlove regression** at 100 Hz — the continuous finger kinematics DB8 was
built for, and what "predicts the tiny constant movements of fingers" requires.
Metrics: per-DOF R², RMSE in degrees, and mean across DOFs (`metrics/regression.py`).

`restimulus` (10-class movement label) is carried through the pipeline and used only for
stratification and per-movement error breakdown — not as the training target.

### 6.3 CNN baseline (`models/cnn_baseline.py`)

Per project decision, the "standard AI" comparator is a conventional CNN — the
architecture family the sEMG literature actually uses on NinaPro.

The CNN **cannot consume multi-rate input**; that is the whole point. It gets the
`resample_common` view (all streams upsampled to 1111 Hz), which is exactly what a
conventional pipeline is forced to do. Same window length, same train/test split, tuned
to comparable accuracy so the energy comparison is at matched utility.

> **Fairness rule.** Energy is only compared *at matched R²*. An SNN that is cheaper and
> worse is not a result. `scripts/06_energy_latency_report.py` refuses to emit the
> headline table if the R² gap exceeds `energy.yaml → fairness.max_r2_gap` (default 0.02),
> and prints the accuracy-matched operating points instead.

---

## 7. Energy: what SynOps means and how we compute it

This section is the answer to "we want to measure energy by synops (idk what that means)".

### 7.1 The idea

In an **ANN**, every connection performs a **MAC** (multiply–accumulate) on *every*
inference, regardless of the data. A 256→128 dense layer always costs 32,768 MACs.

In an **SNN**, a connection does work only when the presynaptic neuron *spikes*. A spike
carries no magnitude, so the postsynaptic operation is a plain **accumulate (AC)** — no
multiplier. If only 4% of neurons spike on a given timestep, only 4% of the connections
do anything.

A **SynOp (synaptic operation)** is one such event: one spike traversing one synapse.

```
SynOps  =  Σ over layers  Σ over timesteps  ( spikes emitted )  ×  ( fan-out )
```

Two effects compound: multiplies become adds (~5× cheaper), and dense activity becomes
sparse activity (~10–100× fewer ops). That product is the entire neuromorphic energy
argument.

### 7.2 The arithmetic

```
E_ANN  =  MACs      × E_MAC
E_SNN  =  SynOps    × E_AC   +   NeuronUpdates × E_neuron
```

`NeuronUpdates` is not optional. Every LIF neuron leaks its membrane potential on every
timestep whether or not it spikes. Papers that omit this term overstate the advantage,
and it is the first thing a competent reviewer checks. `metrics/energy.py` reports the
two terms separately.

**Constants** (`configs/energy.yaml`, all overridable):

*Process-normalised, Horowitz ISSCC 2014, 45 nm / 0.9 V — the field-standard basis:*

| Operation | Energy |
|-----------|--------|
| 32-bit FP multiply | 3.7 pJ |
| 32-bit FP add | 0.9 pJ |
| **32-bit FP MAC** (`E_MAC`) | **4.6 pJ** |
| **32-bit FP accumulate** (`E_AC`) | **0.9 pJ** |
| 32-bit INT add | 0.1 pJ |

Ratio E_MAC : E_AC = **5.1×** before sparsity is counted.

*Hardware-anchored, Loihi (Davies et al., IEEE Micro 2018), 14 nm:*

| Quantity | Energy |
|----------|--------|
| Per synaptic operation | 23.6 pJ @ 0.75 V |
| Within-core neuron update | 81 pJ |

Report **both**. The 45 nm figures give a process-fair comparison against a CNN costed
in the same units; the Loihi figures give a real-silicon anchor. Loihi 2 per-op energy is
not published in comparable form — say so rather than extrapolating.

### 7.3 How the counting is implemented

There is **no single library that does this**, which is why it looks mysterious. It is
forward hooks plus bookkeeping — `src/sie/metrics/synops.py`:

1. Register a forward hook on every spiking layer.
2. Per timestep, record `spike_count = out.sum()`.
3. Multiply by that layer's fan-out:
   - dense `N_in → N_out`: fan-out = `N_out`
   - conv `k × k`, `C_out` maps, stride `s`: fan-out ≈ `k·k·C_out / s²`
4. Accumulate over all timesteps in the window → SynOps **per inference**.
5. `NeuronUpdates = Σ_layers n_neurons × T_timesteps`.

MACs for the CNN (`metrics/macs.py`) use the standard analytic formulas —
conv: `k_h·k_w·C_in·C_out·H_out·W_out`; dense: `N_in·N_out` — cross-checked against
`ptflops`. Optional cross-check of the SNN side against the `syops-counter` package is
wired in `synops.py` behind a flag; our own hook counter is authoritative because it
handles the asynchronous multi-rate branches, which off-the-shelf counters do not.

### 7.4 Normalisation — the part that decides whether the result is real

Both numbers must be **energy per one 18-DOF prediction**, not per timestep and not per
window. The SNN integrates over `T` timesteps to make one prediction; the CNN does one
forward pass. If you divide the SNN cost by `T`, you have inflated the result by `T`.
`metrics/energy.py` takes `n_predictions` explicitly and refuses to run without it.

---

## 8. Latency (claim C3)

Two different quantities, reported separately, because conflating them is the other
standard failure mode:

**Algorithmic latency** — inherent to the method, hardware-independent. This is the
number that transfers to real Loihi. Target: **< 1 s**, per the research question.

`T_window + (ticks BEYOND the window) × dt`, where `dt = 1/1111 Hz = 0.9 ms`.

The tick count comes from the clock grid, not from a config value: a 200 ms window at
1111 Hz is **222 ticks**, and 222 × 0.9 ms = 199.8 ms — the ticks *are* the window. The
network integrates each sample as it arrives rather than buffering and replaying, so
there is nothing to add. **Measured: 200 ms.**

An earlier version of this section wrote `200 + 115 = 315 ms`, using a tick count the
code does not use (`snn.yaml → integration.timesteps: 128`, which nothing reads) and
adding the window to the ticks that span it. The formula and the event-driven mechanism
described in §4 could not both be true.

**Wall-clock latency** — measured, implementation-dependent: `time.perf_counter()` from
the first raw sample entering the encoder to the 18-DOF vector leaving the readout,
reported as median + p90. On the Lava CPU backend this will be *worse*
than the CNN — Lava's CPU simulator is not a fast inference engine. **Say so plainly.**
The honest framing is: *algorithmic* latency is what neuromorphic hardware would deliver;
*wall-clock* on a CPU simulator measures the simulator, not the method.

### 8.1 Measured: C3 is not supported

| model | algorithmic | software wall clock (median) |
|---|---|---|
| SNN (multi-rate) | **200.0 ms** | 23.26 ms/sample |
| CNN ×0.25 | **200.0 ms** | **0.11 ms/sample** |

**Both models wait the same 200 ms of signal**, so there is no algorithmic
latency advantage at matched window length. The asymmetry this section implicitly
assumed — that an event-driven network yields a prediction sooner — does not
exist in this implementation: `readout.py:40-44` averages the **last** 8 membrane
voltages, so no valid output exists before the final tick, and `pipeline.py:163-171`
builds the CNN's view from the already-buffered window. In software the CNN is
~212× faster, which measures the simulator rather than the method.

A latency claim would need a shorter window, an anytime readout, or event-driven
silicon. Deferred to future work; **no advantage is claimed here.**

---

## 9. Hardware and compute

**Lava's simulation backend is CPU-only by design** — it emulates Loihi's semantics, not
its speed, and gets no benefit from a GPU. The GPU is relevant *only* to offline SLAYER
training.

Default is **CPU everywhere** (`configs/snn.yaml → train.device: cpu`). One prototype
subject trains on CPU in a workable time. `--device cuda` is opt-in if you want the
RTX 4060 for the full-subject sweep later.

No Intel INRC / Loihi 2 access is assumed. `neuromorphic/loihi_stub.py` documents the
one-line runtime swap if that changes; every energy number until then is a
**model-based estimate**, and must be labelled as such in the paper.

**Scope: one subject (S1, 3 files, ~3 GB) to green the pipeline end to end.** Scaling to
all 12 is a config change (`configs/data.yaml → subjects`), not a code change.

---

## 10. Repository layout

```
snn_imu_emg/
├── configs/
│   ├── data.yaml            subjects, native rates, decimation, windowing
│   ├── encoders.yaml        per-modality encoder params + clock strategy
│   ├── snn.yaml             lava-dl architecture, neuron params, training
│   ├── cnn_baseline.yaml    comparator CNN
│   └── energy.yaml          E_MAC / E_AC / Loihi constants + citations
├── src/sie/
│   ├── data/
│   │   ├── download.py      resumable DB8 fetcher
│   │   ├── matio.py         .mat → arrays, schema validation
│   │   ├── decimate.py      2 kHz → native rates (polyphase, anti-aliased)
│   │   ├── cache.py         float32 .npz cache, raw eviction
│   │   ├── windows.py       multi-rate windowing + glove target alignment
│   │   └── dataset.py       torch Dataset yielding per-modality tensors
│   ├── encoding/
│   │   ├── base.py          SpikeEncoder ABC (causal, stateful)
│   │   ├── delta.py         send-on-delta / threshold  → EMG
│   │   ├── rate.py          Gaussian population rate   → ACC/GYRO/MAG
│   │   ├── temporal.py      time-to-first-spike (alt)
│   │   └── clock.py         phase accumulators → unified tick grid
│   ├── models/
│   │   ├── snn_branches.py  per-modality SLAYER branch
│   │   ├── fusion.py        asynchronous cross-modal fusion
│   │   ├── readout.py       non-spiking leaky integrator → 18 DOF
│   │   ├── snn_model.py     assembled model
│   │   └── cnn_baseline.py  comparator
│   ├── neuromorphic/
│   │   ├── lava_build.py    trained net → Lava process graph
│   │   ├── run_sim.py       Lava CPU runtime + probes
│   │   └── loihi_stub.py    Loihi 2 path (requires INRC)
│   ├── metrics/
│   │   ├── synops.py        SynOps counter (forward hooks)
│   │   ├── macs.py          analytic MAC counter + ptflops check
│   │   ├── energy.py        SynOps/MACs → joules, both constant sets
│   │   ├── latency.py       algorithmic + wall-clock
│   │   └── regression.py    per-DOF R², RMSE
│   ├── train/
│   └── viz/
├── scripts/                 00 → 07, run in order
├── data/                    raw/ interim/ processed/   (gitignored)
├── results/                 figures/ tables/ models/ logs/
└── tests/
```

---

## 11. Execution order

```
00_download_db8.py           fetch S1 (3 files, ~3 GB)
01_decimate_cache.py         2 kHz → native rates, cache ~154 MB/file, evict raw
02_encode_preview.py         sanity: spike rasters, firing rates, θ calibration
03_train_snn.py              SLAYER training (CPU default)
04_train_cnn.py              baseline, matched accuracy target
05_run_lava_sim.py           export to Lava, run CPU simulation, probe spikes
06_energy_latency_report.py  SynOps/MACs → energy + latency tables
07_ablation_rates.py         C1: phase-accumulator vs resample-common vs single-modality
```

---

## 12. Known risks

| Risk | Why it matters | Mitigation |
|------|----------------|------------|
| Lava on Windows | Lava's CPU backend is developed primarily on Linux; occasional Windows friction | Pinned versions in `requirements.txt`; WSL2 fallback documented in README |
| SNN regression is finicky | Spiking readouts for continuous 18-DOF targets converge poorly vs classification | Non-spiking leaky-integrator readout; classification head retained as a debug fallback |
| Energy result is θ-dependent | A low spike threshold can be tuned to produce any energy number | Report the full θ sweep / accuracy–energy curve, never a single point |
| Wall-clock latency loses to CNN | Lava's CPU simulator is slow; naive reporting kills C3 | Separate algorithmic from wall-clock latency, state the limitation explicitly |
| Estimates ≠ measurements | No Loihi silicon access | Label every joule as model-based; report both 45 nm and Loihi constant sets |
| Single subject | No cross-subject generalisation claim | Scope the paper to a pipeline/feasibility result, or scale to 12 subjects before submission |

---

## 13. Findings from implementation

### 13.1 Training does not require Python 3.10; only the Loihi simulation does

`lava-nc` and `lava-dl` both pin `>=3.10,<3.11`. Making lava-dl SLAYER the only
training path would mean the entire pipeline — windowing, encoding, training,
energy accounting, the CNN comparison — is blocked on one unavailable
interpreter.

So the CUBA-LIF dynamics are implemented directly in PyTorch
(`src/sie/models/neurons.py`) with a surrogate gradient, and
`neuromorphic/lava_build.py` exports trained weights into a Lava graph for the
hardware-faithful simulation. Loihi's actual dynamics — two state variables,
current then voltage, reset to zero — are what is implemented, not a generic LIF.

**What this costs:** the SynOps counted from the float32 PyTorch model differ
slightly from fixed-point hardware. That difference is a real gap and is labelled
as one in every energy figure, rather than being closed by assumption.
`scripts/05_run_lava_sim.py` reports the gap explicitly and exits 0 when lava is
unavailable — it is a fidelity check, not a correctness gate.

### 13.2 The rate mismatch, measured

The tick grid at 1111 Hz over a 200 ms window gives 222 ticks and these duty
cycles:

| modality | native rate | arrivals per window | duty cycle |
|---|---|---|---|
| emg | 1111 Hz | 222 | 1.000 |
| acc | 148 Hz | 29 | 0.131 |
| gyro | 148 Hz | 29 | 0.131 |
| mag | 74 Hz | 14 | 0.063 |

The magnetometer is idle on 94% of ticks and costs nothing on them, because a
gated branch holds state and emits nothing rather than being fed zeros through a
live neuron. That distinction is the whole of claim C1 and it is asserted in
`tests/test_synops.py::test_gated_ticks_cost_nothing`, not merely intended.

For comparison, an exact LCM grid over these four rates would need **164,428 Hz**
— 148× the fastest sensor. That is the premise the phase accumulator exists to
avoid, and it is asserted in `tests/test_clock.py::test_lcm_grid_is_untenable`.

### 13.3 `n_samples` read from dict order, not from a signal channel

`Db8Recording.n_samples` returned `next(iter(arrays.values())).shape[0]`. A DB8
`.mat` also carries scalar metadata (`subject`, `exercise`) as 1×1 arrays, and
dict order put one of those first — so `n_samples` was **1** and `duration_s` was
**0.0005 s**. A four-minute recording produced **zero windows**, and the failure
surfaced three modules downstream as an empty dataset with nothing pointing back
to the cause.

Fixed to read from a known signal channel, with `cache.load()` now cross-checking
the stored duration against what the arrays actually contain and preferring the
arrays.

### 13.4 Training result and the accuracy-matched comparison

45 epochs, 4,000 windows, subject 1, CPU only, 221,458 parameters:

| | value |
|---|---|
| test mean R² (18 DOFs) | **0.8221** |
| test RMSE | 0.423 *(standardized units, NOT degrees — targets are z-scored)* |
| test MAE | 0.279 *(standardized units)* |
| worst / best DOF R² | **0.489 (DOF 8)** / 0.941 |

`energy.yaml → fairness.max_r2_gap` refuses a ratio unless the CNN is within
0.02 R². **Three widths qualify, and the SNN sits between two of them** — ×0.20 at
0.8163 (gap 0.0058) and ×0.25 at 0.8280 (gap 0.0059). The two gaps differ by
0.0001, so neither is meaningfully "the closest," and the accuracy-matched answer
is a **bracket: 4.4×–5.7×**, not a point. An earlier draft said 5.7× because ×0.20
had not been trained yet.

**Why the gate is the important part.** The unmatched comparisons available in the
same table are 14×, 39× and 121×. Any of them could have been the headline by
picking a CNN width after seeing the numbers, and the honest figure is roughly an
order of magnitude below the largest one. A neuromorphic energy claim quoted
without a stated accuracy-matching criterion should be assumed to be one of these.

**What the comparison does not favour.** CNN ×0.25 reaches slightly higher accuracy
than the SNN with 7× fewer parameters (32k vs 221k). The SNN is not the more
compact learner.

**And the win is mostly generic.** 5.72× decomposes as **5.111× × 1.119×** —
E_MAC/E_AC times the op-count ratio. **≈89% is that an accumulate is cheaper than
a multiply-accumulate**, a property of any spiking network. Saying the advantage
"rests on sparse event-driven arithmetic" is right; attributing it to multi-rate
encoding is not, and §4.4 shows multi-rate contributes nothing on this plane.

### 13.5 What an independent audit corrected

A review of the energy pipeline found nine defects, every one of which could have
changed a headline number. They are enumerated in `RESULTS.md §7`. The three that
matter most:

- **The energy script had never run.** It crashed on an attribute that does not
  exist (`EnergyResult.energy_nj`) and on calling `.eval()` on a lambda. Every
  energy and latency figure in the first draft of `RESULTS.md` was hand
  arithmetic presented as pipeline output.
- **Encoder SynOps were not counted at all** — and they are **2.74x** the
  hidden-layer term, the single largest cost. (This section previously said
  2.24x; 2.74x is the measured value over the full test split.)
- **Gated ticks were being charged.** `SynOpsCounter` derived neuron updates from
  tensor shapes, so a branch that slept through 94% of ticks paid for all of them.
  The C1 saving appeared in no reported number, while a test named
  `test_gated_ticks_cost_nothing` passed — because it asserted the property on the
  neuron rather than on the path that gets published.

That last one is the instructive one. The mechanism was correct, the test was
correct, and the number was wrong, because the test and the number came from
different code. There is now a second test asserting it on the reporting path.

### 13.6 The fixed-point cross-check was run, and it passed

§13.1 said the float32-vs-fixed-point gap was "a real gap ... labelled as one
rather than closed by assumption." It has now been measured rather than labelled.
Python 3.10.11 + lava-nc 0.10.0 + lava-dl 0.6.0, 687 windows × 222 ticks, Lava's
`Loihi2SimCfg(select_tag="fixed_pt")` CPU backend:

| | torch fp32 | lava fixed | rel diff |
|---|---|---|---|
| total spikes | 3,614,016 | 3,608,641 | **0.0015** |
| energy nJ/pred | 1,490.0 | 1,489.3 | **−0.047%** |
| mean R² | 0.8207 | 0.8204 | −0.00036 |

`verify_equivalence` passes at rel tol 0.02 (worst layer 0.0051). Negative
controls confirm it can fail: an ungated graph fails 7 of 9 layers, 4-bit weights
8 of 9.

**This firms up energy fidelity, not latency.** The operation counts behind the
energy figure are no longer float32 proxies. The joules-per-operation remain
published constants, and the 200 ms algorithmic latency still comes from the clock
grid alone — the simulation's own runtime measures the laptop.

**A caveat that bounds §4's mechanism.** Branch gating is an *idealisation of an
event-driven substrate*. Real Loihi-1 updates every compartment every timestep,
and stock Lava LIF cannot hold state, so gating needed a custom Process. The
126,144-vs-220,224 neuron-update saving would **not** be realized on Loihi-1 as
specified; charging all 220,224 gives 1,574.7 nJ and a bracket of 4.2×–5.4×. The
small size of that change is further evidence the headline is carried by
accumulate-vs-MAC arithmetic, not by gating.

---

## References

- Krasoulis, Kyranou, Erden, Nazarpour, Vijayakumar (2017). *Improved prosthetic hand
  control with concurrent use of myoelectric and inertial measurements.* — NinaPro DB7/DB8 lineage.
- Horowitz (2014). *Computing's energy problem (and what we can do about it).* ISSCC. — E_MAC / E_AC constants.
- Davies et al. (2018). *Loihi: A Neuromorphic Manycore Processor with On-Chip Learning.* IEEE Micro. — 23.6 pJ/synop.
- Shrestha & Orchard (2018). *SLAYER: Spike Layer Error Reassignment in Time.* NeurIPS. — training method.
- Lava documentation: <https://lava-nc.org>
