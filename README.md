# Finger movement from muscle and motion sensors: spiking vs convolutional networks

This repo predicts 18 finger-joint angles from a forearm band of muscle (sEMG) and motion (IMU) sensors, using the public [NinaPro DB8](https://ninapro.hevs.ch/) dataset. It asks two questions:

1. Do the motion sensors help, or is sEMG enough?
2. Does a spiking neural network (SNN) use less energy than a conventional convolutional network (CNN) of similar accuracy, and does the answer hold when you change the size of both networks?

Twelve people took part in the recordings: ten able-bodied and two with a forearm amputation. Every model is trained on two recording blocks and tested on a third.

![The two networks. The SNN encodes each sensor at its own sampling rate in four spiking branches that meet in a fusion layer. The CNN upsamples all sensors to 1111 Hz and uses four convolution blocks.](docs/images/fig1_networks.png)

*The two networks at nominal size. Both were trained at seven widths, from ×0.06 to ×1.0, and the CNN also at ×0.03.*

## What we found

Accuracy is the median R² over the 18 joints, averaged over the ten able-bodied people. "Calibrated" means the input statistics were updated on the first repetition of the test block (about two and a half minutes, no joint angles needed). Both networks trained for up to 60 epochs.

| Model | Sensors | Without calibration | Calibrated | Estimated energy per prediction |
|---|---|---|---|---|
| CNN ×0.5 | sEMG + gyroscope | 0.644 | **0.706** | 13,153 nJ |
| CNN ×0.25 | sEMG only | 0.638 | 0.656 | 2,637 nJ |
| CNN ×1.0 | all | 0.254 | 0.605 | 57,818 nJ |
| SNN ×0.25 | all | 0.347 | 0.584 | 528 nJ |
| SNN ×0.25 | sEMG only | 0.565 | 0.552 | 385 nJ |
| SNN ×1.0 | all | 0.328 | 0.517 | 2,091 nJ |

**On sEMG alone, the CNN is more accurate.** With each network at its best width, the CNN led by 0.10 (95% interval 0.04 to 0.16, p = 0.004). Training for up to 150 epochs did not close the gap. With all sensors, the answer depends on training length: no clear difference at 60 epochs, and the CNN ahead by 0.06 at 150.

**The SNN's energy saving is mostly about the CNN's sensors.** When both networks use all sensors, SNNs up to ×0.25 need an estimated 15 to 31 times less energy than CNNs of similar accuracy. When both use sEMG alone, that falls to 1.5 to 2.7 times, and larger SNNs save nothing. No SNN came within 0.02 of the best CNN.

![Accuracy against estimated energy for the SNN and the CNN at every width, with sEMG only and with all sensors.](docs/images/fig3_frontier.png)

*Each point is one network width, calibrated. Lines run from the smallest network to the largest.*

**The motion sensors did not clearly help as a set, and they are not all alike.** After calibration, adding all of them made no clear difference. Without calibration, they lowered the average score of every model. One at a time, the magnetometer lowered the CNN's accuracy. The gyroscope raised it at one of the two widths we tried.

![Accuracy of the CNN with each sensor set, with and without calibration, in able-bodied and amputee participants.](docs/images/fig2_sensors.png)

*CNN ×0.5. Open markers: no calibration. Filled markers: calibrated.*

**Both people with an amputation did better on sEMG alone** in 28 of the 29 models we compared. That is still only two people.

![Accuracy with and without calibration at every network width.](docs/images/figS1_calibration.png)

*With all sensors, accuracy depends heavily on calibration. With sEMG alone it hardly moves.*

Every score and test is in [`results/uni/extra/report/`](results/uni/extra/report/report.md).

### Read these numbers with care

- Energy is estimated from operation counts and published 45 nm costs. Nothing was measured on hardware, and memory access is not counted. Counting it could remove a saving of 1.5 to 2.7 times.
- The work was done in two rounds. In the first, the CNN had only 12 epochs and small SNNs were never run on sEMG alone, which made the SNN look better than it is. The second round fixed both, and the numbers above come from it, except the 60-epoch SNNs with all sensors, which are from the first. Its [plan](extra_runs/README.md) was written with the first round's results known.
- Single motion sensors were tested only with the CNN, at two widths, and not with 150 epochs. Treat the gyroscope result as provisional.
- The resampling filters look ahead, so this is offline decoding, not a real-time controller.

## Reproduce it

### 1. The figures and statistics, in about a minute

No dataset, GPU or training needed. These read the saved results in [`results/uni/`](results/README.md) and [`paper/`](paper).

```bash
git clone https://github.com/AitchEm-bot/snn_imu_emg.git
cd snn_imu_emg
pip install matplotlib
python paper/make_extra_figures.py --out figures  # the figures above, as PDFs
python paper/make_extra_statistics.py             # comparisons added after the plan
```

The planned tests of the second round are in [`tests.csv`](results/uni/extra/report/tests.csv), and the energy comparison is in [`matching.csv`](results/uni/extra/report/matching.csv). `extra_runs/report.py` makes both from the per-run files, which are not in the repo.

For the first round, use `paper/make_figures.py` and `paper/make_statistics.py` in the same way.

### 2. Set up for training

Steps 2 to 4 are for the first round. The second round ran on a Colab GPU: open [`notebooks/extra_runs_full.ipynb`](notebooks/extra_runs_full.ipynb) and follow [`extra_runs/README.md`](extra_runs/README.md).

Use Python 3.11. These are the versions the first round was produced with.

```bash
python -m venv .venv
source .venv/bin/activate                         # Windows (Git Bash): source .venv/Scripts/activate
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.4.6 scipy==1.17.1 -r requirements.txt
python -m pytest tests -q
```

The CPU build is deliberate. The SNN steps through 222 small time steps per window, and we measured it slower on an RTX 4060 (34 windows/s) than on one CPU thread (56 windows/s). More cores help because runs go side by side. The second round does use a GPU, by training many SNNs at once.

The run scripts are Bash. On Windows, use Git Bash.

### 3. One participant

This trains, scores and counts operations for participant 2: three SNNs at nominal width, and three sets of six CNN widths. It downloads about 2.2 GB, which is deleted once the smaller cache is built.

```bash
export SIE_SUBJECTS="2"
bash scripts/run_uni.sh --dry-run                 # prints the plan and runs the tests, trains nothing
bash scripts/run_uni.sh --stage data
bash scripts/run_uni.sh --stage baseline
bash scripts/run_uni.sh --stage energy
python scripts/10_aggregate_subjects.py --results results/uni --out results/uni/summary_rerun.json
```

Compare with the saved first-round scores for participant 2: 0.665 for SNN ×1.0 and 0.668 for CNN ×0.5 (12 epochs), both calibrated with all sensors. Expect small differences on other hardware or library versions.

### 4. The whole first round

```bash
bash scripts/run_uni.sh                           # all stages, resumable
```

or in Docker, with the same pinned versions:

```bash
docker compose build
docker compose run --rm sie --dry-run
docker compose up -d && docker compose logs -f
```

Plan for a long run. The first six stages took about 270 hours on a Colab machine with about 8 virtual cores, and the sEMG-only and width sweeps came on top of that. The download is about 25 GB in total and the cache about 4 GB. Each worker can need 3.6 GB of memory, so lower `SIE_JOBS` if you run short. Interrupted runs carry on where they stopped when you repeat the command.

The last stage writes `results/uni/summary.json`, replacing the saved copy. `git checkout -- results/uni/summary.json` brings the original back.

| Stage | What it runs | Paper section |
|---|---|---|
| `data` | Download, then restore each sensor's own sampling rate | Methods |
| `baseline` | SNN ×1.0 and CNN ×0.06 to ×0.5, all sensors | Calibration |
| `energy` | Operation counts and energy estimates | Energy |
| `modality` | CNNs on sEMG only, IMUs only, and eight IMUs | Sensor sets |
| `c1` | Own sampling rates against one common rate (four people) | Supplement |
| `pretrain` | Train on eleven people, test on the twelfth | Transfer |
| `emg` | SNN ×1.0 and six CNN widths on sEMG only | Sensor sets |
| `capacity` | SNN ×0.06 to ×0.5, and CNN ×1.0 | Network size |
| `collect` | Combines everything into `summary.json` | All |

To run it on Google Colab with results saved to Drive, open [`notebooks/colab_campaign.ipynb`](notebooks/colab_campaign.ipynb) and follow [`docs/COLAB.md`](docs/COLAB.md). For a dedicated machine, see [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

The repo holds the combined results, not the trained weights, the per-run files or the dataset.

## What is where

```
extra_runs/  the second round of runs: plan and code
configs/     settings for data, encoders, both networks and energy costs
src/sie/     the library: data, encoding, models, training, metrics
scripts/     numbered steps 00 to 13, and the shell scripts that chain them
tests/       checks on splits, encoders, energy counting and the scripts
results/     saved results (uni/extra/report is the second round, uni/summary.json the first)
paper/       figure and statistics scripts, with their data
notebooks/   the Colab notebooks (extra_runs_full.ipynb is the current one)
docs/        design, plan, lab record and run guides
```

Working on this repo with an AI assistant? Point it at [`AGENTS.md`](AGENTS.md).

[`scripts/README.md`](scripts/README.md) says what each script does, and [`results/README.md`](results/README.md) says which result files are current and which are early single-person tests.

| Document | What it covers |
|---|---|
| [`docs/VALIDATION.md`](docs/VALIDATION.md) | The analysis plan: hypotheses, rules, what would count as failure, and the verdicts. Rules were written down before the runs they cover; the last two parts (V7, V8) were added after earlier results were known. For its dated history, run `git log --follow docs/VALIDATION.md`. |
| [`docs/RESULTS.md`](docs/RESULTS.md) | The full lab record, including results we later withdrew |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | How the networks, encoders and energy counting work, and why |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | One line per experiment |
| [`docs/ANOMALIES.md`](docs/ANOMALIES.md) | Problems found during the runs, such as the missing value in participant 5's file |
| [`docs/archive/`](docs/archive) | Older notes kept for the record |

The documents in `docs/` are dated working notes. Some quote larger energy savings, such as 6.51× or 56 to 164×. Those use a simpler energy price that favours the SNN and compare only with all-sensor CNNs trained for 12 epochs. Where they differ from this page, use this page.

## Data

NinaPro DB8 is published by its maintainers at [ninapro.hevs.ch](https://ninapro.hevs.ch/) and is not redistributed here. The scripts download it directly. If you use it, cite:

> A. Krasoulis, S. Vijayakumar, K. Nazarpour. Effect of user practice on prosthetic finger control with an intuitive myoelectric decoder. *Frontiers in Neuroscience* 13:891, 2019. [doi:10.3389/fnins.2019.00891](https://doi.org/10.3389/fnins.2019.00891)

## Authors and licence

Marwa Khot and Hani Moustafa, University of Wollongong in Dubai. A paper on this work is in preparation.

The code is released under the [MIT licence](LICENSE). It does not cover the NinaPro dataset, which has its own terms.
