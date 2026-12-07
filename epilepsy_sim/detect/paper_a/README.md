# Paper A: reproducing every number

Code for the analyses in *Behind-the-Ear EEG and ECG Fusion for Wearable Seizure Detection: A Patient-Independent Evaluation with Calibrated Thresholds* (R. Mittal and J. Shin, manuscript in preparation).

The scripts here turn cached model outputs into the paper's tables, figures and statistics, and check that nothing in the protocol can see test data. Feature extraction and model training live one folder up (`seizeit2.py`, `general.py`, `siena.py`, `fa_reduction.py`, `stage2.py`).

## Setup

Run all commands from `epilepsy_sim/`. They need the project environment (`uv sync`). Only SzCORE scoring needs the extra `timescoring` package (`uv run --with timescoring ...`).

The datasets are public but not redistributed here:

| Dataset | Source | Fetched by |
|---|---|---|
| SeizeIT2 (125 patients, BTE EEG + ECG + EMG + motion) | OpenNeuro ds005873 v1.1.0, CC0 | `uv run detect/seizeit2.py fetch` (streams the EDFs and stores features only, ~1.7 GB) |
| CHB-MIT Scalp EEG | PhysioNet | `uv run detect/general.py fetch` |
| Siena Scalp EEG | PhysioNet | `uv run detect/siena.py index`, then `uv run detect/siena.py fetch` |

## Order of commands

| Step | Command | Produces | Paper |
|---|---|---|---|
| 0a | `uv run detect/seizeit2.py run` | `results_seizeit2/metrics.json` (all 125 patients, matched sensitivity) | Sec. III-D, Table S2 |
| 0b | `uv run detect/seizeit2.py personal --configs "EEG only (ear)" "EEG + ECG" "EEG + ECG + context + HR-excess"` | cached outputs `data/seizeit2/probs/<setup>_k2.pkl` (71 patients, tuning + later data; general and fine-tuned models) | input of step 2 |
| 0c | `uv run detect/general.py run` and `uv run detect/siena.py run` | `results_general/metrics.json`, `results_siena/metrics.json` | Sec. III-E |
| 0d | `uv run detect/fa_reduction.py target` and `uv run detect/stage2.py --personal --w 20` | `results_seizeit2/fa_reduction.json`, `stage2.json` | Sec. III-F (exploratory) |
| 1 | `uv run detect/paper_a/general_outputs.py "EEG + ECG + context" "EEG + ECG + HR-excess"` | general-model outputs for the ablation setups | Sec. III-C |
| 2 | `uv run detect/paper_a/calibrated.py` | `results/calibrated.json` | Table I, Fig. 2, paired tests |
| 2b | `uv run detect/paper_a/calibrated.py --ablation` | `results/ablation.json` | HR-excess ablation |
| 3 | `uv run --with timescoring detect/paper_a/szcore_eval.py` | `results/szcore.json` | Table II |
| 4 | `uv run detect/paper_a/proxy_stats.py` | `results/proxy.json` | Sec. III-E |
| 5 | `uv run detect/paper_a/figures.py` | `results/figs/*.pdf` | Figs. 2 and 3 |
| 6 | `uv run detect/paper_a/leakage_checks.py` | `results/leakage_checks.json` | Sec. II-C (checks) |
| 7 | `uv run detect/paper_a/verify_numbers.py` | `results/verify_numbers.json`; exit code 1 if any printed number disagrees | all |

Steps 0a–0d train models and take hours. Steps 2–7 run in minutes from the cached outputs. All random choices use fixed seeds (bootstrap seed 2026; training pools seeded per setup), so the results are identical on re-runs.

## What the calibrated protocol does

1. **Patient-wise 5-fold cross-validation.** Each patient's recordings sit in one fold; the model that scores a patient never saw that patient.
2. **Chronological split per patient.** *Tuning* = recordings up to 10 min after the patient's 2nd seizure; *later (test)* = everything after. Windows that straddle the cut are dropped.
3. **One shared threshold per setup**, chosen on the pooled tuning data only (`calibrated.pick_thr`): the highest threshold that reaches a target sensitivity (50/60/70%), or the lowest within a false-alarm budget (1/5/20 per day).
4. **Applied unchanged to the later data.** Sensitivity and false alarms/day are measured there.
5. **Patient-level bootstrap** (1,000 resamples) repeats step 3 inside every resample, so the CIs include threshold-calibration uncertainty.
6. **Paired tests** at each setup's own calibrated threshold: Wilcoxon signed-rank on per-patient false alarms/day, and a paired bootstrap of the ratio of mean false alarms/day.

`leakage_checks.py` tests steps 1–3 directly. For example, it replaces every test output with random numbers and confirms that no threshold changes.

## Results files

`results/` holds the JSON outputs of the steps above. They are committed, so the numbers can be checked without re-running anything: `verify_numbers.py` needs only these files and the `results_*` folders.
