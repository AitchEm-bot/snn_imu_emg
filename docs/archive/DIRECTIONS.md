# Directions — where this project is, and where it could go

> **Note, 30 December 2026.** Written in August 2026 from single-person results that
> were later replaced. For current figures use the [README](../../README.md).

Written 2026-08-22, after the cross-session re-measurement (`RESULTS.md` §A).
This is the step-back assessment, kept here so it is not lost in a chat log.
It is opinion informed by measurement, not a result. Disagree with it freely.

---

## 1. Where we are, in one paragraph

We set out to show that a multi-rate spiking network predicts finger joint
angles from a forearm band at lower energy than a CNN, at matched accuracy.
Under the only honest test — train on two sessions, test on a third, after the
band has been taken off and put back on — that claim shrinks from 4.4×–5.7× to
**≈1.2× (one seed; plausibly a 1.0–1.6× bracket)**, the SNN needs **47× more
parameters** to tie, and a CNN using **only the IMU** beats the full SNN using
every sensor. Multi-rate clocking (C1) and latency (C3) were already not
supported. **The project's goal — higher accuracy at lower energy — is not
achieved on this dataset with this architecture.**

Two things were found on the way that are real and do not depend on the
architecture: the **evaluation protocol** changes the reported accuracy by
~0.75 R², and the **IMU, not EMG, carries the signal**.

---

## 2. What "protocol" means, and why it is a contribution

*Protocol* = the rules of the test: what you train on, what you test on, and
what you are allowed to do in between.

| protocol | what it is | R² on the same weights |
|---|---|---|
| within-session | test on held-out repetitions from the sessions you trained on; band never moved | **~0.85** |
| cross-session, strict | test on a different session; band re-donned; no calibration | **~0.10** |
| cross-session, calibrated | same, plus a few seconds of recalibration on don | **~0.55–0.69** |

Same model. Same weights. The number changes by 0.75 depending only on the
rules. Both architectures do it identically, so it is a property of the
**problem**, not of either model.

Why it counts: a lot of published EMG/IMU decoding reports R² ~0.8–0.9 without
saying which row it is. Anyone designing a prosthesis from those numbers is
designing against a figure that does not survive putting the band on. We
measured the gap, on two architectures, and showed it is first-order (offset and
scale — fixable with a short calibration). That is useful to everyone in the
field, whatever decoder they use.

---

## 3. Three things that are off-target *for a prosthetic*

These are about the **question**, not the execution.

**3.1 Datapath energy is invisible at the system level.** 1,436 nJ/prediction
at 50 Hz is **72 µW**. The matched CNN is 88 µW. Motors draw watts, a radio
milliwatts, the EMG front-end hundreds of µW. Even the withdrawn 5.7× would have
saved ~60 µW on a ~15 Wh battery. Energy-at-the-datapath is academically real
and practically irrelevant to a motorised hand. (It *would* matter for an
implant or a motorless always-on band.)

**3.2 Latency is where event-driven computing could earn its keep, and it was
never tried.** Both models sit at 200 ms because both wait for the window; the
prosthetics literature puts acceptable controller delay around 100–150 ms, so
*both are marginal for control*. An SNN can in principle emit an estimate as
spikes accumulate — **anytime readout** — without waiting for the window to
close. `src/sie/models/readout.py` averages the last 8 ticks; there is no early
readout. This is the one latency claim a CNN structurally cannot make. Untested.

**3.3 Eighteen independent joint angles is the wrong target for a 1–6 DOF
hand.** Hand postures are low-dimensional (a few synergies explain most grasp
variance); prosthetic hands have a handful of actuators with coupled joints; the
metric is currently punished by DOF 18 barely moving. Predicting 2–4 synergy
components is standard and is what the hand can execute.
⚠️ *This would raise the number, which is exactly why it must be declared as a
different question rather than adopted as a rescue. Report both.*

---

## 4. Two baselines a reviewer asks for first

- **Ridge regression on standard windowed EMG/IMU features.** DB8's own authors
  used linear decoders. Never run here. Seconds to run. If it reaches ~0.6 R²,
  both networks are overkill for ~zero energy and the deep-learning framing is
  itself in question. **Run before anything else.**
- **IMU sensor-count ablation: 16 → 8 → 4 → 2.** DB8 uses sixteen Delsys units
  on the forearm. That is not "simple sensors." The consumer-relevant finding is
  how *few* IMUs are enough, not that IMU beats EMG. Cheap with the CNN.

---

## 5. One thing to verify in what we already did

Calibration re-centres the **targets** as well as the inputs (`apply_normaliser`
defaults `normalise_target=True`; nothing un-normalises before R²). So the
calibrated score partly benefits from re-zeroing the glove using test-session
labels. Two readings: legitimate, because the CyberGlove is *also* re-donned
between sessions so the label offset is partly artefact; or optimistic, because
a prosthesis has no glove. Effect is small for the median DOF (0.12σ shift) and
large for DOF 18 (1.08σ — the −3.07 outlier that dragged the mean).
**One flag, one run:** calibrate inputs only, keep targets in training stats.
Report that number alongside.

---

## 6. Caution on certainty

Every SNN number is **one seed**. The matched pair rests on a 0.0068 gap against
a seed SD of ~0.01; with three seeds, ×0.08 (ratio 1.56) may sit inside the gate
too, so C2 is honestly "≈1×, bracket perhaps 1.0–1.6×". Several confident
predictions made during this campaign were wrong and corrected by measurement
(encoder blindness; delete-the-IMU; CNN-cheaper-than-SNN). The conclusions are
measured, but they are n=1, one seed, two days. Hold them loosely until the
multi-subject run.

---

## 7. Where the SNN genuinely fits — and where it does not

Structural picture: a spike op is ~5× cheaper; the SNN gives back ~4× in op
count (222 ticks × dense rate-coded IMU) and needs 47× the parameters. That is
hard to tune away. Event-driven computing makes sense for:

- **sparse signals** — EMG, where it is 5.18× (`RESULTS.md` A.5)
- **anytime latency** — §3.2, untested
- **real neuromorphic hardware with event sensors** — not available here

A defensible neuromorphic story is: SNN on the EMG branch only, early readout,
energy reported as secondary. But said plainly: **the engineering answer for
this device may contain no SNN at all** — a small conv net on a few IMUs. That is
a fine research outcome. It is an uncomfortable one for a project named after
the SNN, and the choice of paper should be made deliberately, before the
university slot, not discovered afterwards.

### On "should we report the failure"

Yes — but a negative result is only worth publishing when three things hold:
(a) the claim was widely assumed, (b) the test was fair, (c) you can explain
*why*. (a) holds: neuromorphic energy wins are routinely reported under soft
comparisons. (c) holds: the op-count mechanism is measured. **(b) does not yet
hold** — the SNN was run at one size with one encoder configuration while the
CNN was swept across 13 widths (`RESULTS.md` A.8). Tuning the SNN *equally* is
not cheating; it is what makes the negative result publishable. Tuning it until
it wins and then stopping would be.

---

## 8. What I would do, in order

1. Ridge baseline + the target-recentring check (§4, §5) — an hour, laptop.
2. IMU sensor-count ablation (§4) — a few hours, laptop.
3. The SNN sweeps the CNN already got: `n_fields` (2/3/4/8), `theta_percentile`,
   `base_rate_hz` (74/148/1111), 3 seeds — a day, laptop. Makes the comparison
   fair in either direction.
4. Keep the university run as planned (`RUNBOOK.md`) — it is about *n* and
   *accuracy*, both right. Add 3 SNN seeds to stage 2.
5. Decide the paper:
   - **(a)** protocol + sensors for prosthetic decoder design, with the SNN as
     one of two decoders, reported honestly — *recommended; it is what the data
     says and it helps the person wearing the hand*
   - **(b)** an SNN paper reframed around EMG sparsity and anytime latency
   - **not (c)** "energy at matched accuracy" — the data no longer supports it
     and the device does not need it

---

## 9. Standing constraints (unchanged)

1. Never change experiment logic, splits, or the model to make results look
   better. Fix only environment, plumbing, bugs.
2. Keep the accuracy-fairness gate (`max_r2_gap = 0.02`).
3. Label every energy/latency number "estimated, not hardware-measured."
4. If a result is negative, report it as-is.
