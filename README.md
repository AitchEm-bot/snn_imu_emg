# Finger movement from muscle and motion sensors: spiking vs convolutional networks

This repo predicts 18 finger-joint angles from a forearm band of muscle (sEMG) and motion (IMU) sensors, using the public [NinaPro DB8](https://ninapro.hevs.ch/) dataset. It asks two questions:

1. Do the motion sensors help, or is sEMG enough?
2. Does a spiking neural network (SNN) use less energy than a conventional convolutional network (CNN) of similar accuracy, and does the answer hold when you change the size of both networks?

Twelve people took part in the recordings: ten able-bodied and two with a forearm amputation. Every model is trained on two recording blocks and tested on a third.

![The two networks. The SNN encodes each sensor at its own sampling rate in four spiking branches that meet in a fusion layer. The CNN upsamples all sensors to 1111 Hz and uses four convolution blocks.](docs/images/fig1_networks.png)

*The two networks at nominal size. Both were trained at seven widths, from ×0.06 to ×1.0.*

## What we found

Accuracy is the median R² over the 18 joints, averaged over the ten able-bodied people. "Calibrated" means the input statistics were updated on the first repetition of the test block (about two and a half minutes, no joint angles needed).

| Model | Sensors | Without calibration | Calibrated | Estimated energy per prediction |
|---|---|---|---|---|
| CNN ×0.5 | sEMG only | 0.619 | **0.631** | 9,231 nJ |
| CNN ×1.0 | all | 0.251 | 0.596 | 57,818 nJ |
| CNN ×0.25 | sEMG only | 0.571 | 0.592 | 2,637 nJ |
| SNN ×0.25 | all | 0.347 | 0.584 | 528 nJ |
| SNN ×1.0 | all | 0.328 | 0.517 | 2,091 nJ |

SNN energies here use the full price: every neuron update and the output layer are charged. `summary.json` stores a simpler price that gives about half as much (248 and 1,026 nJ for these two). The conversion is `full_nj` in [`paper/make_figures.py`](paper/make_figures.py).

**The motion sensors did not clearly help.** After calibration, dropping them changed able-bodied accuracy by +0.02 to +0.08, and none of those differences was statistically clear. Without calibration they lowered the average score of every model. Both people with an amputation did better on sEMG alone in every model we tested both ways, but that is two people.

![Accuracy with and without calibration for all sensors and for sEMG alone, in able-bodied and amputee participants.](docs/images/fig2_calibration.png)

*Open markers: no calibration. Filled markers: calibrated. With all sensors, accuracy depends heavily on calibration. With sEMG alone it hardly moves.*

![Change in accuracy when sensors are removed, for each person.](docs/images/fig3_sensors.png)

*What happens when sensors are removed. Right of zero means the smaller sensor set did better. Yellow markers are the two people with an amputation.*

**The SNN works best well below its nominal size.** At a quarter of the width it averaged 0.012 below the best all-sensor CNN and 0.047 below the best sEMG-only CNN. Neither gap was clear, which is not the same as showing they are equal.

**The energy saving depends on what you compare with.** The six smaller SNNs used an estimated 8.3 to 76 times less energy than all-sensor CNNs of similar accuracy, but at most 9.5 times less than CNNs using sEMG alone. The full-size SNN needed more energy than its matched sEMG-only CNN.

![Accuracy against estimated energy for the SNN and the CNN at every width.](docs/images/fig4_frontier.png)

*Each point is one network width. Lines run from the smallest network to the largest.*

### Read these numbers with care

- Energy is estimated from operation counts and published 45 nm costs. Nothing was measured on hardware, and memory access is not counted. Counting it would shrink the SNN's advantage.
- The CNN was under-trained: it had 12 epochs, the SNN up to 60. First results with 60 epochs raise the smaller sEMG CNNs by about 0.03 to 0.07.
- The smaller SNNs were never run on sEMG alone, where the CNN did best.
- Both are being fixed in [one last round of runs](extra_runs/README.md), so the numbers on this page will change.
- The resampling filters look ahead, so this is offline decoding, not a real-time controller.

## Reproduce it

### 1. The figures and statistics, in about a minute

No dataset, GPU or training needed. These read the saved results in [`results/uni/summary.json`](results/uni/summary.json) and [`paper/figure_data.json`](paper/figure_data.json).

```bash
git clone https://github.com/AitchEm-bot/snn_imu_emg.git
cd snn_imu_emg
pip install matplotlib
python paper/make_figures.py --out figures        # the paper's data figures, as PDFs
python paper/make_statistics.py                   # the paired tests and group energy matching
```

`make_statistics.py` prints the mean difference, 95% interval, p and q for each comparison, with and without participant 1, who was used in the pilot. It does not cover the energy matching done person by person or the firing rates, which came from per-run files that are not in the repo.

### 2. Set up for training

Use Python 3.11. These are the versions the results were produced with.

```bash
python -m venv .venv
source .venv/bin/activate                         # Windows (Git Bash): source .venv/Scripts/activate
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.4.6 scipy==1.17.1 -r requirements.txt
python -m pytest tests -q
```

The CPU build is deliberate. The SNN steps through 222 small time steps per window, and we measured it slower on an RTX 4060 (34 windows/s) than on one CPU thread (56 windows/s). More cores help because runs go side by side. The [extra runs](extra_runs/README.md) do use a GPU, by training many SNNs at once.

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

Compare with the saved scores for participant 2: 0.665 for SNN ×1.0 and 0.668 for CNN ×0.5, both calibrated with all sensors. Expect small differences on other hardware or library versions.

### 4. Everything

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
extra_runs/  the last round of runs: plan, code and report
configs/     settings for data, encoders, both networks and energy costs
src/sie/     the library: data, encoding, models, training, metrics
scripts/     numbered steps 00 to 13, and the shell scripts that chain them
tests/       checks on splits, encoders, energy counting and the scripts
results/     saved results (uni/summary.json is the final one)
paper/       figure and statistics scripts, with their data
notebooks/   the Colab notebooks (extra_runs_full.ipynb is the current one)
docs/        design, plan, lab record and run guides
```

Working on this repo with an AI assistant? Point it at [`AGENTS.md`](AGENTS.md).

[`scripts/README.md`](scripts/README.md) says what each script does, and [`results/README.md`](results/README.md) says which result files are final and which are early single-person tests.

| Document | What it covers |
|---|---|
| [`docs/VALIDATION.md`](docs/VALIDATION.md) | The analysis plan: hypotheses, rules, what would count as failure, and the verdicts. Rules were written down before the runs they cover; the last two parts (V7, V8) were added after earlier results were known. For its dated history, run `git log --follow docs/VALIDATION.md`. |
| [`docs/RESULTS.md`](docs/RESULTS.md) | The full lab record, including results we later withdrew |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | How the networks, encoders and energy counting work, and why |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | One line per experiment |
| [`docs/ANOMALIES.md`](docs/ANOMALIES.md) | Problems found during the runs, such as the missing value in participant 5's file |
| [`docs/archive/`](docs/archive) | Older notes kept for the record |

The documents in `docs/` are dated working notes. Some quote larger energy savings, such as 6.51× or 56 to 164×. Those use a simpler energy price that favours the SNN and compare only with all-sensor CNNs. Where they differ from this page, use this page.

## Data

NinaPro DB8 is published by its maintainers at [ninapro.hevs.ch](https://ninapro.hevs.ch/) and is not redistributed here. The scripts download it directly. If you use it, cite:

> A. Krasoulis, S. Vijayakumar, K. Nazarpour. Effect of user practice on prosthetic finger control with an intuitive myoelectric decoder. *Frontiers in Neuroscience* 13:891, 2019. [doi:10.3389/fnins.2019.00891](https://doi.org/10.3389/fnins.2019.00891)

## Authors and licence

Marwa Khot and Hani Moustafa, University of Wollongong in Dubai. A paper on this work is in preparation.

The code is released under the [MIT licence](LICENSE). It does not cover the NinaPro dataset, which has its own terms.
