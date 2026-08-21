> **Dated audit, 2026-08-08. SUPERSEDED IN PART.** H3 (the split) is now fixed
> AND re-measured — see `RESULTS.md` §A. The 5.7x figure this audit analyses was
> withdrawn on re-measurement and is now **1.22x**. The audit is kept as the
> record of what was known at the time.

# Validity Audit — Marwa's Multi-Rate SNN (`snn_imu_emg`)

**Auditor:** Claude (5 parallel subagents + independent code execution), for Hani Moustafa
**Date:** Aug 2026 · **Scope:** NinaPro DB8, subject 1, acquisitions 1–3
**Method:** read the full source tree; ran the 20-test suite (all pass); re-derived the energy numbers against the real `MultiRateSNN`/`SynOpsCounter`; ran the actual rate-ablation end-to-end on synthesized DB8-format data; reproduced the train/test split with the real functions. The 1 GB+ raw data was not re-downloaded — claims were checked against the committed `results/*.json`.

---

## Executive verdict

**The project is honest and its headline numbers are arithmetically correct and reproducible.** The RESULTS.md is unusually self-critical (it already lists 9 fixed defects and 3 outstanding ones, and almost every self-report checked out). Nothing is fabricated; no number is inflated by classic data leakage.

**But the scientific *contribution* is weaker than the framing implies, in three specific ways that matter for a paper:**

1. **The 5.7× energy win is mostly generic, not the project's novelty.** It decomposes as **5.11× (an accumulate is cheaper than a multiply-accumulate) × 1.12× (op-count).** The multi-rate gating — the actual contribution (C1) — moves the ratio only from ~4.6× to 5.7×, i.e. **~19% of the headline.** The claim that the win "rests entirely on sparse event-driven arithmetic / multi-rate encoding" over-attributes to the novelty.
2. **The novelty (C1) is still unproven** — exactly as RESULTS admits. The multi-rate *advantage* (accuracy-per-joule vs a synchronous SNN) has never been measured; the ablation is now runnable but hasn't been run to convergence, and the sparsity knob meant to isolate it is dead code.
3. **The accuracy (R² 0.822) is real but measured under a non-standard, undocumented split** that is optimistic relative to DB8's intended protocol and is not reproducible from the config.

**Bottom line:** this is a legitimate, submittable workshop result *if reframed honestly* — correct the energy attribution, run the C1 ablation, and document (or fix) the split. As-is, a sharp reviewer would land on exactly points 1–3.

---

## What is solid (verified, give credit)

- **No data leakage.** The split is genuinely by repetition (`split_by_repetition`, not random/contiguous), and the reported run subsamples 128,349→4,000 windows at stride 32, spacing retained windows 640 ms apart — so **0 of 41 test windows share a single sample with train** (confirmed by running the real functions). Normaliser and spike-encoders are fit on **train windows only** (`pipeline.py:205,209`). ✓
- **Energy arithmetic is exact and conservative.** `(1,522,537 synops + 126,144 updates) × 0.9 = 1,483,813 pJ`; `1,852,032 MACs × 4.6 = 8,519,347 pJ`; ratio **5.7415×**. Fan-outs correct, no double-count, both models costed at **45 nm**, Loihi never used as a ratio numerator (the code even documents the sign-flip). The fairness gate (|ΔR²|≤0.02) is genuinely enforced and the headline uses the **closest** matched point (the conservative choice), withholding the inflated 14×/39×/121×. ✓
- **The multi-rate gating mechanism is correctly implemented and real in the *reported* number.** CUBA-LIF dynamics are Loihi-faithful (two states, current-before-voltage, reset-to-zero, surrogate backward-only); idle ticks truly freeze state and are excluded from `neuron_updates` (reproduced to the integer: 126,144 gated vs 220,224 all-on). No label leakage across the time dimension. ✓
- **The CNN baseline is fair** on every load-bearing axis: same data, split, normaliser, loss, training loop, seed, and 18 targets; accuracy-matched via a pre-registered gate. It is not hobbled (it reaches R² 0.86 at ×1). ✓
- **The write-up does not oversell.** n=1 is stated in line 3; C1 is consistently down-scoped across all three docs; the "SNN is not the more efficient learner (7× more params)" admission is voluntary and correct. ✓

---

## Findings — severity-ranked

### HIGH (address before submitting)

**H1 — The energy win is ~5.1× "AC-cheaper-than-MAC" and only ~1.1× everything-else; multi-rate gating is ~19% of it.**
Decomposition (reproduced): `5.742× = (E_MAC/E_AC = 4.6/0.9 = 5.111×) × (CNN_MACs/SNN_ops = 1.123×)`. Removing multi-rate gating (updates 126,144→220,224; encoder synops are gating-invariant at 73% of the total) drops the ratio to **~4.6×** — so gating contributes **~19%** of the headline. *Impact:* the central energy story is "spiking uses cheap accumulates," a generic SNN property, not this project's multi-rate novelty. RESULTS §2/§3's "rests entirely on sparse event-driven arithmetic" is imprecise. **Fix:** report the decomposition explicitly and reframe C2 as "≈5× from event-driven accumulate arithmetic, of which the multi-rate encoding contributes ~1.1×." Evidence: `results/energy_latency.json`, `metrics/energy.py`.

**H2 — C1 (the novelty) is unproven, and the tool meant to isolate it is dead code.** The rate-ablation (`scripts/07_ablation_rates.py`) is now correct and runnable (defect #6 genuinely fixed — an agent ran all three arms: phase-accumulator 126,144 updates vs resample-common 220,224 vs downsample 14,880), but it isolates only *energy*, not *accuracy-per-joule* — no arm was trained to convergence, so multi-rate encoding has **never been shown to beat a synchronous SNN**. Compounding it, `spike_rate_penalty` (`train/loops.py:54`) builds a tensor from Python ints → **no gradient** (`requires_grad=False`, verified empirically), and is switched off (`snn.yaml:88 = 0.0`). So the reported sparsity is *natural, untuned* and there is **no accuracy–energy frontier**. **Fix:** repair the penalty to be differentiable, sweep it, and run the ablation arms to convergence to place them on the accuracy-per-joule plane. This is the difference between "mechanism verified" and "contribution demonstrated."

**H3 — Reported R² uses a non-standard, undocumented split; not reproducible from the config.** `configs/data.yaml` documents holding out **acquisition 3** (`test_acquisition: 3`) with `val_repetitions: [9,10]` — but none of `test_acquisition`, `val_repetitions`, `fit_on`, or `seed` is ever read. `pipeline.py:182` hardcodes `test_repetitions=(9,10), val_repetitions=(8,)`. Two consequences: (a) **reps 9–10, which the config labels *validation*, are used as the *test* set** that produces 0.8221; (b) acquisition 3 — DB8's designated held-out session — is **trained on**. So the number is a within-corpus held-out-repetition score (no electrode doff/don shift), **optimistic** vs the cross-session generalization the config describes, and not reproducible from the config. Independently found by two agents. **Fix:** make `prepare()` read `data.yaml`'s split (hold out A3), re-report under that protocol, or — at minimum — state the actual split honestly and stop calling A3 "held out."

> **RESOLVED IN CODE, NOT YET IN THE NUMBERS.** `pipeline.resolve_split_protocol` now reads `scope.test_acquisition` and `splits.val_repetitions` with no fallbacks; `MultiRateWindow` carries its `acquisition`; test is the whole of A3 (13,218 windows) and the repetition-pooled path was deleted rather than kept behind a flag. Window budgets became per-split, because a pooled pre-split budget sized the test set by corpus proportion (~400 windows from a nominal 4,000). Every results JSON now stamps a `split_protocol` block, and `scripts/06` refuses to call two accuracies comparable when the SNN and CNN files disagree on it. Guarded by `tests/test_split_protocol.py` (12 tests), which reproduces the original failure deliberately. **Every number in `RESULTS.md` still predates the fix and is stale until the pipeline is re-run.** Measured context for what to expect: A3 carries a sensor-placement shift the old test set did not (acc/mag channel means move up to ~2 training σ), but the EMG delta threshold that sets spike rate differs by only 4.1%, so accuracy is exposed and energy largely is not.

### MEDIUM

**M1 — Encoder spike-*generation* compute is uncounted.** The Gaussian population-rate and delta encoders run in `TickGridDataset.__getitem__` (`pipeline.py:133-146`), never in `model.forward`, so they appear in neither SynOps nor MACs — only the *injection* (encoder→first-layer synapses, already 73% of SNN synops) is charged. For IMU/EMG there are no native spiking sensors, so this is real digital work. The datapath caveat names memory/routing but **not encoder generation** — the sharpest asymmetry favoring the SNN. **Fix:** state this boundary explicitly; ideally cost the encoder generation and report it separately.

**M2 — The 20 tests don't guard the load-bearing claims.** They rigorously cover mechanism-adjacent primitives (fan-outs, arrival counts, duty cycle, windowing shapes, single-batch gating) but: (a) `test_encoder_synops_are_not_silently_zero` tests an **unused helper** — the reported encoder term (68% of energy) is computed *inline* in `scripts/06:93-104` and is untested; (b) the **5.7× ratio and fairness gate are untested** (the testable `Comparison` class in `energy.py` is dead code; the script inlines both); (c) **decimation/anti-aliasing has zero tests** — `test_decimation.py` is a stub, so the "restore native rates without folding" premise of the whole study is asserted in prose only; (d) `test_..._IN_THE_REPORTED_PATH` runs a single forward and can't catch the multi-batch accumulation bug it's named for. **Fix:** add regression tests on the *actual reported path* (encoder term, ratio, gate) and an anti-aliasing test (a tone above Nyquist must attenuate, not fold).

**M3 — CNN config `architecture:` block is dead code.** The tuned per-block kernels/pool/head in `configs/cnn_baseline.yaml:16-26` never run; the model that builds is the code default (`cnn_baseline.py:29-36`; uniform kernel 5, 343,698 params at ×1). The baseline is still legitimate and unhobbled, but the config misrepresents it and harms reproducibility. **Fix:** wire the config through or delete the dead block.

**M4 — Weak DOFs masked by the mean.** Mean R² 0.822 hides that **2 of 18 joints sit at R² ≈ 0.49 and 0.63** (`snn_training.json worst_dof_r2=0.489`). The CNN shares the same weak DOF (idx 8 ≈ 0.58), so it's likely intrinsic label noise — but no doc discloses the per-DOF spread. **Fix:** report per-DOF R² (or at least the worst), and note the shared weakness as evidence it's the joint, not the model.

**M5 — Energy measured over only 96 predictions.** `n_predictions_counted = 96` (`--batches 6 × batch 16`), though 4,000 windows were prepared. Neuron-updates are exact (deterministic), but 73% of the energy is the data-dependent encoder term resting on 96 unshuffled test windows. **Fix:** count over the full test set and disclose n where the energy number is presented (currently §3 cites only `--max-windows 4000`, which a reader will mistake for the sample size).

### LOW

**L1 — Latent leakage fragility.** The by-repetition split has no guard gap; without the incidental stride-32 subsample, ~35.7% of test windows would overlap train windows (rest interleaves between movement reps). Safe in the reported run, but add a one-window guard gap so it's leak-safe at any `--max-windows`.
**L2 — Off-by-one drops the freshest slow-sensor sample.** A floor/round mismatch drops the last acc/gyro/mag sample per window (~3% acc/gyro, ~7% mag) — specifically the right-edge sample closest to the causal target. Minor, disclosed.
**L3 — Doc inconsistencies** (in a project whose selling point is traceability): ARCHITECTURE §13.5 says encoder/hidden ratio **2.24×**, the artifact and RESULTS say **2.75×**; README says decimation is **20× smaller**, its own numbers give **6.8×**; ARCH labels RMSE "in degrees" but 0.423 is standardized units; "128,349 windows" and "0.771 R² at 12 epochs" don't appear in the five committed JSONs. **Fix:** reconcile or cite.

---

## Priority fix list (for Marwa, before Aug 31 draft)

1. **Reframe the energy claim** with the decomposition (H1) — this is the honest, and still-good, story: ~5× lower datapath energy, driven mainly by event-driven accumulate arithmetic, with the multi-rate encoding a smaller additional factor.
2. **Run the C1 ablation to convergence** and fix the sparsity penalty (H2) — turns "mechanism verified" into a measured contribution; this is the paper's actual novelty.
3. **Document or fix the split** (H3) — read `data.yaml` or state plainly that this is held-out-repetition on A1–A3, not a cross-session A3 holdout.
4. State the **encoder-generation boundary** (M1) and the **n=96** energy sample (M5); add the **anti-aliasing / ratio / encoder** regression tests (M2).
5. Report **per-DOF R²** (M4) and reconcile the **doc numbers** (L3).

None of these is fatal. The result is real and the engineering is careful; the work needed is honest reframing plus running one ablation — not new modeling.

---

*Full per-dimension agent findings (leakage, energy, models/C1, tests, honesty) are available on request; this report is their verified synthesis. Every file:line reference was checked against the staged source.*
