# Anomaly log — campaign incidents and their evidence

One entry per event, newest first, following the template in `COLAB.md` §9.
Mirror campaign-side entries into `results/uni/ANOMALIES.md` on the Drive so
they travel with the results they annotate.

---

## 2026-09-09, stage baseline+energy, subject 5, all seeds

- **What happened:** every S5 training job (SNN and CNN, 3 seeds, all widths)
  reported `train loss nan` from epoch 0 and early-stopped at epoch 9 with
  `best val R2 -inf`; every S5 scoring job crashed with
  `TypeError: Expected state_dict to be dict-like, got <class 'NoneType'>`;
  the S5 energy jobs COMPLETED and wrote garbage
  (`energy_s5.seed*.json`: near-zero SNN energy from a zero-spike model, NaN
  fairness gaps).
- **Evidence:** Marwa's logs `results/logs/uni/s5_*.log` (all 18);
  local reproduction of the data defect: `scripts/12_diagnose_subject.py
  --subjects 5` on a fresh download.
- **Root cause (verified locally on a byte-identical fresh download):** the
  shipped `S5_E1_A1.mat` ends with one all-NaN glove row — the final sample
  (row 2,081,529 of 2,081,529, all 18 channels; every other value in the file
  is finite). The glove stream stopped one sample before the others.
  Decimation's FIR smeared that one 2 kHz sample into the last 11 glove
  samples at 100 Hz; the normaliser's unguarded mean then made every target
  NaN; NaN gradients made every weight NaN in one step. The raw file was
  auto-evicted on the VM by a check that could not see NaN.
- **Classification:** data defect in the dataset as published (plumbing on our
  side: the pipeline failed to detect it).
- **Action:** pre-registered non-finite data rule + fail-fast guards
  (VALIDATION.md §2 rules 12–13, commit history 2026-09-09). Under the rule,
  S5 loses ~6 of ~89,000 windows (0.007 %), all at the tail of A1; its test
  session (A3) is untouched. S5's poisoned outputs and cache are deleted and
  re-run; no other subject is affected (their training was finite), and the
  LOSO stage had not yet run.
