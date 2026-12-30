# For AI assistants working in this repo

Read this first, whoever you are working for. Two people (Marwa and Hani) and their assistants share this repo. Last updated 31 December 2026.

## Where the project stands

- The original study is finished. Its results are in `results/uni/summary.json` and explained in [`README.md`](README.md).
- One last round of training runs is planned. The plan is [`extra_runs/README.md`](extra_runs/README.md) and the notebook is [`notebooks/extra_runs_full.ipynb`](notebooks/extra_runs_full.ipynb). It includes everything from [`notebooks/colab_extra_runs_fixed.ipynb`](notebooks/colab_extra_runs_fixed.ipynb) and picks up the runs that one finished.
- After that, the paper is updated from `results/uni/extra/report/`. No further training is planned.

## Rules

1. **One Colab session at a time** on the shared Drive folder. Both notebooks write to the same place. `extra_runs/session_check.py` checks this.
2. **Do not change the plan once runs have started.** That means `extra_runs/plan.py`, the configs, the seeds, the data splits and the tests in `report.py`. A bug fix is fine: say what it was in the commit message and which runs it affects.
3. **Never overwrite results.** `results/uni/summary.json`, the logs and the other notebook stay as they are. New results go in `results/uni/extra/`.
4. **Report what comes out,** including results that favour the CNN. Do not drop runs or people because of their scores.
5. **Before asking for more training, check what is saved.** The weights and training curves are on Drive, and `runs.csv` has one row per network. Most new comparisons need no training.
6. **Work on a branch and open a pull request.** Do not force-push, and pull before you push.
7. **This repo is public.** Do not commit the manuscript, Drive links, emails or participant recordings.

## What words mean here

- *Calibrated*: input statistics updated on the first repetition of the test block. *Strict*: not.
- *×0.25*: a network with a quarter of the nominal layer widths.
- *Energy*: always an estimate from operation counts. *Full* pricing charges every neuron update and the output layer; *simplified* does not. Use full in the text.
- *S11, S12*: the two participants with an amputation. *S1*: the pilot participant.

## Useful commands

```bash
python -m pytest tests -q                      # must pass before any run
python extra_runs/plan.py                      # number of runs per stage
python extra_runs/run.py --dry-run             # what is left (needs data/interim)
python extra_runs/run.py --smoke               # tiny version of everything
python extra_runs/report.py                    # tables and tests from what is finished
```

`docs/OPERATOR.md` and `docs/COLAB.md` are for the original run. Their advice to use a CPU does not apply to the extra runs.
