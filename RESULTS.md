# Results — Multi-Rate SNN on NinaPro DB8

**Scope: subject 1, acquisitions 1–3.** DB8 has 12 subjects; this is one.

Every number is traceable to a file in `results/`. An earlier draft reported
energy and latency figures the pipeline had **never produced** — the energy script
was crashing on two bugs and I wrote the arithmetic by hand. §7 lists that and
eight other defects an independent audit found.

---

## 1. Data

| | |
|---|---|
| source | `ninapro.hevs.ch/files/DB8/` — direct HTTP, no login, no licence gate |
| raw download | 2.25 GB (3 files), ~7 min, resumable |
| decimated cache | 330 MB (6.8× smaller) |
| windows produced | 128,349 at 200 ms / 20 ms stride |

NinaPro ships DB8 **upsampled to 2 kHz and synchronised**, erasing the rate
mismatch the research question is about. Step one decimates back to native rates.

### The rate mismatch, measured

222 ticks at 1111 Hz over a 200 ms window.

| modality | native rate | arrivals/window | duty cycle |
|---|---|---|---|
| emg | 1111 Hz | 222 | **1.000** |
| acc | 148 Hz | 29 | 0.131 |
| gyro | 148 Hz | 29 | 0.131 |
| mag | 74 Hz | 14 | **0.063** |

The magnetometer is idle on 94% of ticks and costs nothing on them — a gated
branch holds state rather than being fed zeros through a live neuron. An exact LCM
grid would need **164,428 Hz**, 148× the fastest sensor.

---

## 2. Accuracy — and the accuracy-matched operating point

Held out by **repetition**, not at random (consecutive windows overlap 90%).

| model | parameters | test mean R² | gap to SNN | matched? |
|---|---|---|---|---|
| **SNN** (45 epochs) | 221,458 | **0.8221** | — | — |
| CNN ×0.15 | 15,239 | 0.7675 | 0.0546 | no |
| **CNN ×0.25** | **32,178** | **0.8280** | **0.0059** | **yes** |
| **CNN ×0.35** | **54,967** | **0.8381** | **0.0160** | **yes** |
| CNN ×0.5 | 100,178 | 0.8446 | 0.0225 | no |
| CNN ×1 | 343,698 | 0.8598 | 0.0377 | no |
| CNN ×2 | 1,260,818 | 0.8616 | 0.0395 | no |

The SNN went from 0.771 at 12 epochs to **0.8221** at 45. Two CNN widths land
inside the 0.02 fairness limit, so for the first time the energy comparison is
legitimate.

**The uncomfortable part:** CNN ×0.25 reaches slightly *higher* accuracy with
**7× fewer parameters** (32k vs 221k). The SNN is not the more efficient learner
here; the energy argument rests entirely on sparse event-driven arithmetic, not on
model compactness.

---

## 3. Energy — C2, finally answerable

`results/energy_latency.json`, from
`06_energy_latency_report.py --max-windows 4000 --batches 6`.

### SynOps per prediction

| term | value |
|---|---|
| hidden layers | 4.058 × 10⁵ |
| **encoders → first layer** | **1.117 × 10⁶** |
| **total** | **1.523 × 10⁶** |
| neuron updates (gated ticks excluded) | 1.261 × 10⁵ |

The encoder term is **2.75× the hidden term** — the largest single cost, and it
was missing entirely until the audit.

### The result

Both models costed at **45 nm CMOS**, datapath-only.

| model | R² | gap | energy/prediction | ratio |
|---|---|---|---|---|
| **SNN** | 0.8221 | — | **1,484 nJ** | — |
| **CNN ×0.25** | 0.8280 | 0.0059 | 8,519 nJ | **5.7×** |
| **CNN ×0.35** | 0.8381 | 0.0160 | 12,877 nJ | **8.7×** |
| CNN ×0.5 | 0.8446 | 0.0225 | 20,995 nJ | withheld (14.1×) |
| CNN ×1 | 0.8598 | 0.0377 | 57,818 nJ | withheld (39.0×) |
| CNN ×2 | 0.8616 | 0.0395 | 178,943 nJ | withheld (120.6×) |

**At the closest accuracy-matched point the SNN uses 5.7× less estimated energy.**

That number matters most for what it is *not*. The unmatched comparisons give
14×, 39×, 121× — and any of them could have been the headline by choosing a CNN
width after seeing the results. The fairness gate exists to make that impossible,
and the honest figure is roughly an order of magnitude smaller than the largest
available one.

### Four things that bound this

**Both models at one node.** Loihi is 14 nm and has no dense MAC datapath
(`e_mac_pj` is NaN by design). Costing the SNN on Loihi and the CNN on 45 nm and
dividing compares process nodes as much as architectures — and on these counts it
**flips the sign**, making the SNN *more* expensive than CNN ×0.5. The Loihi
figure (46,150 nJ) is reported as a deployment anchor, never as a ratio numerator.

**The two constant sets measure different things.** Loihi's 23.6 pJ/synop is a
system-level silicon measurement (core, SRAM, routing); Horowitz's 0.9 pJ is a
bare adder. That is why the same network costs 31× more under Loihi constants.

**45 nm figures exclude memory,** which dominates on real hardware. Both models are
charged datapath-only so the comparison is internally consistent, but it assumes
similar memory behaviour — and a sparse event-driven network and a dense
convolution do not have that.

**Estimates, not measurements.** Nobody has run this on a chip.

---

## 4. Latency

| | |
|---|---|
| algorithmic | **200.0 ms** |
| wall clock (CPU simulation) | 19.0 ms/sample over 96 samples |

**Corrected from 399.8 ms.** 222 ticks × 0.900 ms = 199.8 ms **is** the 200 ms
window — the ticks carry it. Adding both assumed buffer-then-replay, the
synchronous behaviour this design exists to avoid.

Wall clock is never added to the algorithmic figure and never presented as
hardware latency: a CPU simulation of Loihi is faithful, not fast.

---

## 5. Claim status

| claim | status |
|---|---|
| **C1** rate reconciliation | **mechanism verified, advantage not yet isolated.** Gating is real at the neuron and now in the reported number. The ablation controls were repaired but have not been run to completion, so the *contribution* of multi-rate encoding versus a synchronous SNN is still unmeasured. |
| **C2** lower energy | **5.7× at matched accuracy** (45 nm, datapath-only, estimated). Supported, with the four caveats above. |
| **C3** lower latency | **200 ms algorithmic**, well under the 1 s target. Comparable CNN latency not measured on the same basis. |

---

## 6. Verification

**20 tests passing**, including two added because the audit showed the existing
gating test asserted the property on the neuron while the *published* number came
from a different path:

- `test_gated_ticks_cost_nothing_IN_THE_REPORTED_PATH`
- `test_encoder_synops_are_not_silently_zero`

Independently verified: SynOps layer pairing correct (branch last layers → fusion
weights, fan-out 128; fusion → readout, fan-out 18); CUBA-LIF matches Loihi (two
state variables, current before voltage, reset-to-zero, surrogate backward-only);
state reset between batches; normaliser and encoders fitted on training windows
only; windowing indices and the 128,349 window count exact.

---

## 7. What the audit corrected

| # | defect | effect |
|---|---|---|
| 1 | energy script crashed on `EnergyResult.energy_nj` and `.eval()` on a lambda | **every energy/latency number was unsourced** |
| 2 | encoder → first-layer SynOps never counted | synaptic cost understated **2.75×** |
| 3 | SNN costed on Loihi, CNN on 45 nm, then divided | **flipped the sign** of C2 |
| 4 | counter charged gated ticks | C1's saving appeared in **no** reported number |
| 5 | `readout_macs / n_predictions` when already per-prediction | 96× understated *and* double-counted |
| 6 | ablation used `clock.strategy = "uniform"`, not a valid strategy | **both controls raised** |
| 7 | rate encoder given a 148 Hz ceiling for the 74 Hz magnetometer | mag spikes roughly doubled |
| 8 | latency added the window to the ticks spanning it | 399.8 → **200.0 ms** |
| 9 | energy report defaulted to 1,000 windows; training used 4,000 | mismatched encoder calibration |

Fixing #4 exposed two more of my own: the gate-aware counter was overwritten
rather than accumulated (producing firing rates above 1.0 spike/neuron/tick,
arithmetically impossible — there is now a `check_rates()` guard), and `0 × NaN`
made the Loihi figure NaN. Separately, the width sweep **overwrote**
`cnn_training.json` instead of merging, which would have discarded the widths
needed for the accuracy-matched comparison.

Still outstanding: `spike_rate_penalty` builds a tensor from Python ints and
carries **no gradient**, so sweeping it would change nothing; `data.yaml`'s split
protocol is not read; the last acc/gyro/mag sample of each window is dropped by a
floor/round mismatch between windowing and the clock.

---

## 8. Reproducing

```powershell
$py = "..\.venv311\Scripts\python.exe"
& $py scripts\00_download_db8.py
& $py scripts\01_decimate_cache.py
& $py scripts\02_encode_preview.py
& $py scripts\03_train_snn.py --max-windows 4000 --epochs 45
& $py scripts\04_train_cnn.py --max-windows 4000 --epochs 12 --width-sweep 0.15 0.25 0.35 0.5 1.0 2.0
& $py scripts\06_energy_latency_report.py --max-windows 4000 --batches 6
& $py -m pytest tests\ -q      # 20 passing
```

`--max-windows` must match between training and the energy report: it selects the
window subsample, which sets the train split, which sets the encoder calibration
the SynOps are counted from.
