"""Paper A, step 1: general-model outputs on every eligible SeizeIT2 patient's tuning and later (test) data.

Same features, training pool, patient-wise 5-fold split and chronological tune/test split as
seizeit2.collect_probs(), but only the GENERAL model (trained on other patients) is fitted, which is
all the calibrated protocol of Paper A uses. Used for:
  * the HR-excess ablation (EEG + ECG + context, EEG + ECG + HR-excess), and
  * a reproducibility check: recomputing a setup whose outputs are already cached and comparing.

No test patient is ever in its own model's training data: the model for patient s is the one
trained on the folds that exclude fold(s). Each patient's own data is only scored, never fitted.

Usage (from epilepsy_sim/):
  uv run python detect/paper_a/general_outputs.py "EEG + ECG + context" "EEG + ECG + HR-excess"
Output: data/seizeit2/probs/<slug>_k2_general.pkl  ({patient: {"tune"|"test": {"general": [(p, t, seizures, hours), ...]}}})
"""
import sys, json, pickle
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import seizeit2 as sz  # noqa: E402

K = 2


def outputs(cname, folds=5):
    out_path = sz.PROBS / f"{sz.slug(cname)}_k{K}_general.pkl"
    if out_path.exists():
        print("cached:", out_path.name)
        return out_path
    groups = sz.CONFIGS[cname]
    runs = [r for r in json.loads((sz.FEAT / "index.json").read_text()) if (sz.FEAT / f"{r['run']}.npz").exists()]
    subs, fold = sz.subject_folds(runs, folds)
    by = {s: [r for r in runs if r["sub"] == s] for s in subs}
    rng = sz.pool_rng(cname)
    Xs, ys, fs_ = [], [], []
    for r in runs:  # identical pool sampling to collect_probs()
        X, y, _ = sz.load(r["run"])
        keep = (y == 1) | (rng.random(len(y)) < sz.neg_frac(cname))
        Xs.append(sz.design(X, groups)[keep]); ys.append(y[keep]); fs_.append(np.full(keep.sum(), fold[r["sub"]], np.int8))
    Xp, yp, fp = np.vstack(Xs), np.concatenate(ys), np.concatenate(fs_)
    del Xs, ys, fs_
    gen = {}
    for f in range(folds):
        gen[f] = sz.model_for(cname).fit(Xp[fp != f], yp[fp != f])
        print(f"{cname}: fold {f} model trained", flush=True)
    data = {}
    for s in [s for s in subs if sz.split_patient(by[s], K)]:
        tune, test = sz.split_patient(by[s], K)
        data[s] = {}
        for which, lst in (("tune", tune), ("test", test)):
            recs = []
            for r, cut in lst:
                X, y, t = sz.load(r["run"])
                if cut is None:
                    sel, szs = np.ones(len(t), bool), [tuple(v) for v in r["seizures"]]
                elif which == "tune":
                    sel, szs = t <= cut, [tuple(v) for v in r["seizures"] if v[0] <= cut]
                else:
                    sel, szs = t - sz.WIN > cut, [tuple(v) for v in r["seizures"] if v[0] > cut]
                if sel.any():
                    z = sz.design(X, groups)[sel]
                    recs.append((gen[fold[s]].predict_proba(z)[:, 1].astype(np.float32), t[sel].astype(np.int32), szs, sel.sum() * sz.STEP / 3600))
            data[s][which] = {"general": recs}
    out_path.write_bytes(pickle.dumps(data))
    print("saved", out_path.name, len(data), "patients")
    return out_path


if __name__ == "__main__":
    for c in sys.argv[1:]:
        outputs(c)
