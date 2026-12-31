# The extra runs: plan and guide

Written 31 December 2026, before any of these runs were started, apart from the first session described below. This page says what is run, why, and how each result will be read. The code reads the list of runs from [`plan.py`](plan.py), so the two cannot drift apart (a test checks the totals).

**To run it:** open [`notebooks/extra_runs_full.ipynb`](../notebooks/extra_runs_full.ipynb) in Google Colab, choose a GPU with High-RAM, and run the cells in order. The notebook downloads a fixed version of the code (the tag `extra-runs-v1.1`), so every session uses the same one.

## Why one more round

The study compared the two networks unevenly. The CNN trained for 12 epochs and the spiking network (SNN) for up to 60. The small SNNs, which gave the best trade-off, were only trained with all sensors, although the CNN did best on sEMG alone. So two questions are open:

1. With the same training budget, which network is more accurate on sEMG alone, and by how much?
2. At the same accuracy, does the SNN still need less energy when both networks use sEMG alone?

## What was already known when this was written

We are not blind to the outcome, and the paper should say so.

- All results of the original study.
- The first session of [`colab_extra_runs_fixed.ipynb`](../notebooks/colab_extra_runs_fixed.ipynb): the first seed of the 60-epoch CNNs. For able-bodied participants, calibrated:

| CNN, first seed | Median R² at 60 epochs | Change from 12 epochs (three seeds) | Participants who improved |
|---|---|---|---|
| sEMG ×0.25 | 0.660 | +0.068 | 10 of 10 |
| sEMG ×0.5 | 0.664 | +0.033 | 9 of 10 |
| all sensors ×0.25 | 0.583 | +0.019 | nine participants scored |
| all sensors ×0.5 | 0.608 | +0.033 | 8 of 9 |
| all sensors ×1.0 | 0.580 | -0.015 | nine participants scored |

This changed the plan in three ways.

- **The CNN was under-trained, the small ones most.** The energy comparison depends on small CNNs, so every CNN width is retrained at 60 epochs, plus a smaller one (×0.03).
- **60 epochs may not be enough either.** Some of these CNNs were still improving near the end, and so were roughly half of the original small SNNs. Both networks are therefore also trained for 150 epochs.
- **The gap to beat grew.** The best sEMG CNN is now about 0.08 above the best SNN of the original study, so small SNNs on sEMG are the runs that decide the paper's main claim.

## The runs

Three seeds and all twelve participants unless noted. Epochs are an upper limit: training stops early after 10 epochs (as in the study) without improvement.

| Stage | Runs | Question |
|---|---|---|
| `core` | CNN ×0.03 to ×1.0 on sEMG and on all sensors, SNN ×0.06 to ×0.5 on sEMG; 60 epochs. Plus repeats of runs we already have, done first | Questions 1 and 2, and: does the faster code give the same results? |
| `ridge` | Ridge regression on sEMG and on all sensors | Does either network beat a linear model? |
| `budget` | The sEMG networks again with 150 epochs, and the larger all-sensor ones | Does the answer depend on when training stops? |
| `sensors` | CNN on sEMG plus accelerometer, gyroscope or magnetometer; motion sensors only; eight motion sensors only; S11 and S12 without their empty sensor slots | Which motion sensor helps or hurts? |
| `recipe` | Three times higher and lower learning rates (first seed); four times more training data | Was one network given a worse recipe? |
| `twelve` | The missing entries of the original 12-epoch CNN table | Completes the published table |
| `transfer` | Train on eleven people, test on the twelfth, sEMG only (first seed) | Do the networks work for a new person? |
| `longer` | The remaining all-sensor widths with 150 epochs | Completes the 150-epoch table |
| `error` | No training. Error in glove units for every saved network, old and new | Reviewers ask for errors, not only R² |

In total 1,872 CNNs, 804 SNNs and 24 ridge fits, minus those already finished. The stages run in this order, so if a session is lost the most important results exist first.

## How the results will be read

`python extra_runs/report.py` computes all of this and reports every test, whichever way it comes out.

- **Main result.** Each network at its best width, sEMG alone, calibrated, 60 epochs. The width is chosen on the other participants, never on the person being scored. Mean paired difference over the ten able-bodied participants, 95% interval, exact Wilcoxon test. The two participants with an amputation are shown one by one.
- **Energy.** For each SNN, the cheapest CNN with the same sensors that is at most 0.02 less accurate. Both energy prices are shown, and the full one is the main one. All energies are estimates from operation counts.
- **A claim counts only if it holds in both budgets** (60 and 150 epochs). If they disagree, the paper reports both and claims neither.
- **"No clear difference" is not "equal".** The interval is given every time.
- **Tests come in families** (one per question and protocol) with Benjamini-Hochberg correction. The main comparison is a single planned test and is not corrected. Results without S1, the pilot participant, are shown alongside.
- **No run is dropped because of its score.** A failed run is repeated with the same seed.
- **Test data are not used to choose anything.** The learning-rate and data-size runs show how much the recipe matters. They do not replace the main recipe afterwards.

## Is the faster code the same code?

| | How it is faster | How we know it gives the same results |
|---|---|---|
| CNN | [`cnn_worker.py`](cnn_worker.py) runs the original `scripts/04` and `scripts/09` unchanged, on a GPU, without preparing the same data again each time | Same windows in the same order (tested). On a CPU the training log for participant 10 follows the first session's log closely |
| SNN | [`stacked_snn.py`](stacked_snn.py) trains up to 36 networks of the same size at once on a GPU | Tests compare it with the original network and optimiser step by step. Six networks from the study, scored again, give the same R² (to 0.00001) and the same energy |

Dropout uses different random numbers, so a retrained network is not identical to its original twin, only equivalent. That is why the run starts with repeats, and the report opens with these limits: mean difference within 0.02 in R², and within 5% in energy.

Both SNN repeats were already done once on an RTX 4060 on 31 December, only to check the code (all twelve participants, three seeds each). Differences are new minus original, able-bodied means:

| Repeat | Calibrated R² [95% interval] | Strict R² [95% interval] | Energy |
|---|---|---|---|
| SNN ×1.0, sEMG | +0.002 [-0.019, +0.024] | -0.003 [-0.010, +0.004] | -1.0% |
| SNN ×0.25, all sensors | -0.008 [-0.033, +0.018] | -0.022 [-0.091, +0.048] | -0.9% |

One value is outside the 0.02 limit: the strict score with all sensors. That score moves by about 0.08 between seeds of the same network, so 0.02 was too tight a limit for it. **We changed that rule after seeing the result:** the report now shows this one value for information instead of as a check. All other limits are as first written. Training did not stop earlier than in the original sEMG runs, and the training-loss curves match.

**Fixed after the run (31 December).** The run used the tag `extra-runs-v1`. Its report showed "n/a" for every CNN ×1.0 and left that width out of all comparisons, because `report.py` looked for "1.0" where the training scripts write "1". The tag `extra-runs-v1.1` corrects the report only. The training code, the trained networks and their scores are the same, and nothing was trained again.

**Package versions.** The original runs used torch 2.13.0 for CPU, numpy 2.4.6 and scipy 1.17.1. This notebook keeps Colab's own versions, because they fit its GPU. `results/uni/extra/sessions.txt` records the versions and the code used in every session. Scoring the original networks again at the end shows whether the versions matter.

**If a check fails,** do not mix the new SNN results with the old ones. Compare new with new only (the 60- and 150-epoch tables are complete on sEMG without the old runs), say so in the paper, and train the two most important widths with the original code: `SIE_SNN_WIDTHS="0.25 0.125" bash scripts/run_colab_extra.sh --stage r2` from the first notebook.

## How this differs from the first notebook

[`colab_extra_runs_fixed.ipynb`](../notebooks/colab_extra_runs_fixed.ipynb) stays as it is, with its results. This one uses the same folder names, so its finished runs count.

| | First notebook | This one |
|---|---|---|
| Machine | CPU, High-RAM | GPU, High-RAM (works on a CPU, slowly) |
| 60-epoch CNNs | ×0.25, ×0.5 (and ×1.0 with all sensors) | All eight widths, both sensor sets |
| SNNs on sEMG | ×0.125 and ×0.25; four more optional | All six, at 60 and 150 epochs |
| Longer training | No | Both networks |
| One motion sensor added | 12 epochs | 12 and 60 epochs |
| Learning rate, more data, new person | No | Yes |
| Tests, energy matching, figure | Table only | Yes |
| Error in glove units, ridge | Yes | Yes, using its scripts |

## Not included, on purpose

- **Recurrent or transformer baselines.** The paper asks about one spiking and one convolutional design at many sizes. This is a limitation to state.
- **Errors in degrees.** DB8's glove values are not calibrated to degrees, so errors are in glove units.
- **The five combined finger movements** some DB8 papers report. The weights for combining the 18 channels are not on the dataset page. If we get them, `scripts/14_error_degrees.py --doa` applies them to the saved networks without training.

## Files

| File | What it does |
|---|---|
| `plan.py` | The list of runs |
| `run.py` | Runs everything; `--dry-run`, `--smoke`, `--stages` |
| `cnn_worker.py`, `snn_lane.py` | The CNN and SNN halves of `run.py` |
| `stacked_snn.py`, `snn_score.py` | Training and scoring many SNNs at once |
| `snn_data.py`, `batched.py`, `configs.py` | Data preparation and settings |
| `session_check.py` | Stops two sessions from using one Drive folder |
| `report.py` | Tables, tests, energy matching and the figure |

Everything needed for later questions is kept: the trained networks and training curves on Drive, and one row per network in `results/uni/extra/report/runs.csv`.
