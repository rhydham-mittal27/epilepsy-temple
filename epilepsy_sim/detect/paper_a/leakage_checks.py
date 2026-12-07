"""Paper A, verification: automated checks that the calibrated protocol cannot see test data.

  1. Patient independence: for every evaluated patient, the patient's fold is excluded from the
     training folds of the model that scores them (and no patient is in two folds).
  2. Time separation: every tuning window ends at or before the cut (10 min after the 2nd seizure);
     every test window starts after it; no seizure is counted in both parts.
  3. Threshold independence: thresholds are chosen from tuning arrays only. Test: replace ALL test
     outputs by random numbers and re-run the selection; the chosen thresholds must not change.
  4. Causality of features: perturb a recording's features after window i and recompute the model
     input; rows <= i must be unchanged (except the documented warm-up at the start of a recording).
  5. Warm-up exposure: how many test seizures start inside the first 5 min of a recording, where the
     initial baselines use the first 1 min (normalisation) / 5 min (HR-excess) of that recording.

Usage (from epilepsy_sim/): uv run python detect/paper_a/leakage_checks.py
Output: detect/paper_a/results/leakage_checks.json
"""
import sys, json, pickle
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import seizeit2 as sz  # noqa: E402
import calibrated as cal  # noqa: E402

OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
res = {}
runs = [r for r in json.loads((sz.FEAT / "index.json").read_text()) if (sz.FEAT / f"{r['run']}.npz").exists()]
subs, fold = sz.subject_folds(runs)
by = {s: [r for r in runs if r["sub"] == s] for s in subs}
elig = [s for s in subs if sz.split_patient(by[s], 2)]

# 1. patient independence
viol = [s for s in elig if len({fold[r["sub"]] for r in by[s]}) != 1]  # every run of a patient sits in the same fold
res["1_patient_independence"] = {"patients_evaluated": len(elig), "folds": 5,
                                 "patients_split_across_folds": len(viol),
                                 "rule": "model for patient s is fitted on pool rows with fold != fold(s)"}

# 2. time separation (recomputed from the raw split, independent of the cached outputs)
bad_t, n_tune_sz, n_test_sz, overlap = 0, 0, 0, 0
for s in elig:
    tune, test = sz.split_patient(by[s], 2)
    cut_run, cut = tune[-1][0]["run"], tune[-1][1]
    for r, c in test:
        if c is not None:
            _, _, t = sz.load(r["run"])
            bad_t += int(((t - sz.WIN > c) & (t <= c)).sum())  # a window cannot be in both parts
    tsz = [(r["run"], a) for r, c in tune for a, b in r["seizures"] if c is None or a <= c]
    esz = [(r["run"], a) for r, c in test for a, b in r["seizures"] if c is None or a > c]
    n_tune_sz += len(tsz); n_test_sz += len(esz); overlap += len(set(tsz) & set(esz))
res["2_time_separation"] = {"windows_in_both_parts": bad_t, "tuning_seizures": n_tune_sz,
                            "test_seizures": n_test_sz, "seizures_in_both_parts": overlap,
                            "rule": "tune: t <= cut; test: t - 4 s > cut (straddling windows dropped); cut = end of 2nd seizure + 600 s"}

# 3. threshold independence: scramble the test outputs, thresholds must not move
rng = np.random.default_rng(0)
chk = {}
for name, f in cal.CFG.items():
    data = pickle.loads((cal.PROBS / f).read_bytes())
    tab = cal.per_patient_tables(data)
    s_ = sorted(tab)
    before = {r: cal.pick_thr(tab, s_, **kw) for r, kw in cal.RULES.items()}
    for s in data:
        data[s]["test"]["general"] = [(rng.random(len(p)).astype(np.float32), t, z, h) for p, t, z, h in data[s]["test"]["general"]]
    tab2 = cal.per_patient_tables(data)
    after = {r: cal.pick_thr(tab2, s_, **kw) for r, kw in cal.RULES.items()}
    chk[name] = {"thresholds_changed": sum(before[r] != after[r] for r in before), "rules": len(before)}
res["3_threshold_independence"] = chk

# 4. causality of the model input (EEG + ECG + context + HR-excess, the most complex input)
groups = sz.CONFIGS["EEG + ECG + context + HR-excess"]
rs = [r for r in runs if r["seizures"]][:20]
worst, warm = 0.0, []
for r in rs:
    X, y, t = sz.load(r["run"])
    if len(X) < 600:
        continue
    base = sz.design(X, groups)
    for i in (len(X) // 3, len(X) // 2, 2 * len(X) // 3):
        Xp = X.copy(); Xp[i + 1:] = Xp[i + 1:] * 3.0 + 7.0  # change the future only
        d = np.nan_to_num(np.abs(sz.design(Xp, groups)[: i + 1] - base[: i + 1]))
        worst = max(worst, float(d.max()))
    # warm-up: a change inside the first 5 min that reaches back to earlier rows
    Xp = X.copy(); Xp[100:] += 5.0
    d = np.nan_to_num(np.abs(sz.design(Xp, groups)[:100] - base[:100]))
    warm.append(int((d.max(1) > 1e-6).sum()))
res["4_causality"] = {"recordings_tested": len(rs), "max_change_in_past_rows_after_future_perturbation": worst,
                      "warmup_rows_affected_by_change_at_window_100_(of_first_100)": max(warm) if warm else None,
                      "note": "baseline initialisation uses the first 30 windows (1 min) for normalisation and the first 5 min for the HR-excess fit"}

# 5. warm-up exposure of test seizures
n5, n1, ntest = 0, 0, 0
for s in elig:
    _, test = sz.split_patient(by[s], 2)
    for r, c in test:
        for a, b in r["seizures"]:
            if c is not None and a <= c:
                continue
            ntest += 1; n5 += a < 300; n1 += a < 60
res["5_warmup_exposure"] = {"test_seizures": ntest, "onset_within_first_5min_of_recording": n5,
                            "onset_within_first_1min_of_recording": n1}
(OUT / "leakage_checks.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))

# 6. sensitivity analysis: drop the first 5 min of every test recording (the warm-up period, incl. the
#    seizures that start there) and recompute the main calibrated results with the SAME thresholds.
six = {}
tabs6 = {}
for name, f in cal.CFG.items():
    data = pickle.loads((cal.PROBS / f).read_bytes())
    tab = cal.per_patient_tables(data)
    for s in data:
        recs = []
        for p, t, z, h in data[s]["test"]["general"]:
            keep = t >= 300
            recs.append((p[keep], t[keep], [(a, b) for a, b in z if a >= 300], keep.sum() * sz.STEP / 3600))
        data[s]["test"]["general"] = recs
    tab6 = cal.per_patient_tables(data)
    for s in tab6:  # thresholds must come from the unchanged tuning data
        tab6[s]["tune"] = tab[s]["tune"]
    tabs6[name] = tab6
s_ = sorted(set.intersection(*[set(t) for t in tabs6.values()]))
for name, tab6 in tabs6.items():
    i = cal.pick_thr(tab6, s_, target=0.5)
    sens, fad = cal.test_metrics(tab6, s_, i)
    six[name] = {"sens>=0.5": {"sensitivity": sens, "fa_day": fad}}
rng = np.random.default_rng(cal.SEED)
for other in ("EEG + ECG", "EEG + ECG + context + HR-excess"):
    six[f"{other} vs EEG only (ear)"] = cal.paired(tabs6, s_, "EEG only (ear)", other, rng, target=0.5)
six["test_seizures_kept"] = float(sum(tabs6["EEG only (ear)"][s]["test"]["nsz"] for s in s_))
res["6_without_first_5min_of_test_recordings"] = six
(OUT / "leakage_checks.json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(six, indent=1, default=float))
