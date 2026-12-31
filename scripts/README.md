# Scripts

`run_uni.sh` runs the whole study in order and is the only one you need to reproduce it. The numbered scripts are the steps it calls, plus a few used only in the early single-person work.

## Used for the final results

| Script | What it does |
|---|---|
| `run_uni.sh` | Runs every stage, or one with `--stage`. `--dry-run` prints the plan. |
| `run_colab.sh`, `colab_setup.sh` | The same on Google Colab, saving to Drive |
| `_env.sh` | Finds the repo, Python and core count for the other shell scripts |
| `00_download_db8.py` | Downloads DB8 (resumable) |
| `01_decimate_cache.py` | Restores each sensor's own sampling rate and saves a smaller cache |
| `03_train_snn.py` | Trains the SNN |
| `04_train_cnn.py` | Trains the CNN at one or more widths |
| `06_energy_latency_report.py` | Counts operations and estimates energy |
| `07_ablation_rates.py` | Compares own sampling rates with one common rate |
| `09_protocol_comparison.py` | Scores trained models with and without calibration |
| `10_aggregate_subjects.py` | Combines all runs into `results/uni/summary.json` |
| `11_figures.py` | Draws the planned figures from `summary.json` |
| `12_diagnose_subject.py` | Checks a participant's data for missing or dead channels |

The paper's figures and statistics come from [`paper/make_figures.py`](../paper/make_figures.py) and [`paper/make_statistics.py`](../paper/make_statistics.py).

## Used for the extra runs

These serve the [last round of runs](../extra_runs/README.md).

| Script | What it does |
|---|---|
| `run_extra_full.sh` | Everything in `extra_runs/plan.py`, then the report. Called by `notebooks/extra_runs_full.ipynb`. |
| `run_extra.sh`, `run_cached.py` | The first version of these runs, from `notebooks/colab_extra_runs_fixed.ipynb` |
| `14_error_degrees.py` | Scores saved networks in glove units |
| `15_extra_report.py` | The first version's results table |
| `11_ridge_baseline.py` | Ridge regression, now for every participant |

## Early single-person tests

These produced the files in `results/probe/` and `results/ablation/`. They were run on participant 1 while the method was being worked out, and the final results do not use them.

| Script | Question |
|---|---|
| `02_encode_preview.py` | What do the spike encoders produce? |
| `05_run_lava_sim.py` | Does the SNN behave the same in Intel's Lava simulator? Needs Python 3.10 with `lava-nc` and `lava-dl`; see `requirements.txt`. |
| `06b_energy_latency_figure.py` | Figure for the first energy comparison |
| `08_aggregate_ablation.py`, `run_ablation_sweep.sh` | First test of the sampling-rate question |
| `11_ridge_baseline.py` | How well does plain ridge regression do? |
| `13_c2_rematch.py` | Does the energy ratio change with the accuracy measure? |
| `run_probe.sh`, `run_probe2.sh`, `run_probe2_job1.sh` | How much training data, and how small a CNN? |
| `run_modality_ablation.sh`, `run_modality_energy.sh` | Which sensors matter? |
| `run_sensor_count.sh` | How few IMUs are enough? |
| `run_snn_sweep.sh` | Which encoder settings suit the SNN? |
