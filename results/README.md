# Results

There are two current sets of results, one for each round of runs. Both cover all twelve participants.

**`uni/extra/report/` holds the second round** (December 2026): both networks with 60 and 150 epochs, small spiking networks on sEMG alone, and one motion sensor at a time. The README's numbers come from here, except the spiking networks with all sensors at 60 epochs, which are from the first round. Start with [`report.md`](uni/extra/report/report.md). `runs.csv` has one row per network, `tests.csv` every test and `matching.csv` the energy comparison for each participant. The plan is in [`extra_runs/README.md`](../extra_runs/README.md).

**`uni/summary.json` holds the first round**, in which the CNN trained for 12 epochs. [`paper/figure_data.json`](../paper/figure_data.json) has its score for each participant and the CNN training curves.

In `summary.json`, `factors` has one block per question:

| Block | Question |
|---|---|
| `protocol` | How much does accuracy change with calibration? |
| `architecture` | SNN against CNN with all sensors, matched on accuracy |
| `sensors` | sEMG only, IMUs only, eight IMUs |
| `encoding` | Own sampling rates against one common rate |
| `training_data` | Trained on other people against trained on your own data |
| `architecture_emg` | SNN against CNN on sEMG only |
| `capacity` | Both networks at seven widths |

Scores are the median R² over 18 joints, averaged over three seeds per person where three were run. Participants 1 to 10 are able-bodied. Participants 11 and 12 have an amputation and are always reported separately. Energies are in picojoules per prediction, use the simplified price, and are estimates. The README quotes a fuller price; `full_nj` in [`paper/make_figures.py`](../paper/make_figures.py) converts.

Everything else here is from early tests on participant 1 and is kept as a record. Some of it was scored on a split that was later corrected (see [`docs/RESULTS.md`](../docs/RESULTS.md)), so do not quote it.

| Path | Contents |
|---|---|
| `ablation/`, `ablation_rates*.json` | First sampling-rate test |
| `probe/` | Training size, sensor and encoder tests |
| `snn_training.json`, `cnn_training.json`, `energy_latency.json`, `encoding_preview.json` | First SNN and CNN comparison |
| `lava_crosscheck.json` | Check against the Lava simulator |

Trained weights and logs are not in the repo.
