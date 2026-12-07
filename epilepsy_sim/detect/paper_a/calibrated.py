"""Paper A, step 2: calibrated (primary) results, patient-level bootstrap CIs and paired tests.

Protocol. For each setup, ONE shared alarm threshold is chosen on the pooled TUNING data of all
evaluated patients (each patient's recordings up to 10 min after their 2nd seizure), either
  * the highest threshold whose tuning sensitivity reaches a target (50/60/70%), or
  * the lowest threshold whose tuning false-alarm rate is within a budget (1/5/20 per day),
and applied unchanged to every patient's LATER (test) data. Only the general model (trained on
other patients) is used. Test outputs never enter pick_thr().

Uncertainty. 95% CIs: patient-level bootstrap (B = 1000) that re-runs the threshold choice inside
every resample, so they include calibration uncertainty.
Paired comparisons (each setup vs BTE EEG alone, at each setup's own calibrated threshold):
Wilcoxon signed-rank test on per-patient false alarms/day, paired bootstrap CI of the ratio of
mean false alarms/day, number of patients with fewer false alarms, seizures detected.

Usage (from epilepsy_sim/): uv run python detect/paper_a/calibrated.py [--ablation]
Inputs : data/seizeit2/probs/*.pkl (seizeit2.py finetune/collect_probs, or general_outputs.py)
Output : detect/paper_a/results/calibrated.json  (main setups)
         detect/paper_a/results/ablation.json    (with --ablation: HR-excess / context ablation)
"""
import sys, json, pickle, argparse
from pathlib import Path
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import seizeit2 as sz  # noqa: E402

PROBS = sz.PROBS
OUT = HERE / "results"
CFG = {"EEG only (ear)": "eeg_only_ear_k2.pkl",
       "EEG + ECG": "eeg_ecg_k2.pkl",
       "EEG + ECG + context + HR-excess": "eeg_ecg_context_hr_excess_k2.pkl"}
ABL = {"EEG only (ear)": "eeg_only_ear_k2.pkl",
       "EEG + ECG": "eeg_ecg_k2.pkl",
       "EEG + ECG + HR-excess": "eeg_ecg_hr_excess_k2_general.pkl",
       "EEG + ECG + context": "eeg_ecg_context_k2_general.pkl",
       "EEG + ECG + context + HR-excess": "eeg_ecg_context_hr_excess_k2.pkl"}
GRID = np.unique(np.round(np.r_[np.linspace(0.02, 0.98, 97), 1 - np.logspace(-1.7, -3.5, 30)], 5))
TARGETS = (0.5, 0.6, 0.7)
BUDGETS = (1, 5, 20)
RULES = {**{f"sens>={t}": {"target": t} for t in TARGETS}, **{f"fa<={b}/day": {"budget": b} for b in BUDGETS}}
B = 1000
SEED = 2026


def per_patient_tables(data, model="general"):
    """Per patient and part (tune/test): detected seizures and false alarms at every GRID threshold, seizures, hours."""
    tab = {}
    for s, d in data.items():
        row = {}
        for part in ("tune", "test"):
            rows = sz.score_fast(d[part][model], GRID, as_list=True)
            row[part] = dict(det=np.array([r["detected"] for r in rows], float), nsz=float(rows[0]["seizures"]),
                             fa=np.array([r["false_alarms"] for r in rows], float),
                             h=float(sum(x[3] for x in d[part][model])))
        tab[s] = row
    return tab


def pick_thr(tab, subs, target=None, budget=None):
    """Index into GRID chosen on the pooled TUNING data of `subs` only (repeats allowed)."""
    det = sum(tab[s]["tune"]["det"] for s in subs); nsz = sum(tab[s]["tune"]["nsz"] for s in subs)
    fa = sum(tab[s]["tune"]["fa"] for s in subs); h = sum(tab[s]["tune"]["h"] for s in subs)
    if target is not None:
        ok = np.flatnonzero(det / max(nsz, 1) >= target)
        return int(ok[-1]) if len(ok) else 0
    ok = np.flatnonzero(fa * 24 / max(h, 1e-9) <= budget)
    return int(ok[0]) if len(ok) else len(GRID) - 1


def test_metrics(tab, subs, i):
    det = sum(tab[s]["test"]["det"][i] for s in subs); nsz = sum(tab[s]["test"]["nsz"] for s in subs)
    fa = sum(tab[s]["test"]["fa"][i] for s in subs); h = sum(tab[s]["test"]["h"] for s in subs)
    return det / max(nsz, 1), fa * 24 / max(h, 1e-9)


def boot(tab, subs, rng, **kw):
    i = pick_thr(tab, subs, **kw); sens, fad = test_metrics(tab, subs, i)
    bs = []
    for _ in range(B):
        sb = list(rng.choice(subs, len(subs)))
        bs.append(test_metrics(tab, sb, pick_thr(tab, sb, **kw)))
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    return dict(threshold=float(GRID[i]), sensitivity=sens, sens_ci=[lo[0], hi[0]], fa_day=fad, fa_ci=[lo[1], hi[1]])


def paired(tabs, subs, base, other, rng, **kw):
    ia, ib = pick_thr(tabs[base], subs, **kw), pick_thr(tabs[other], subs, **kw)
    a = np.array([tabs[base][s]["test"]["fa"][ia] * 24 / tabs[base][s]["test"]["h"] for s in subs])
    b = np.array([tabs[other][s]["test"]["fa"][ib] * 24 / tabs[other][s]["test"]["h"] for s in subs])
    da = int(sum(tabs[base][s]["test"]["det"][ia] for s in subs)); db = int(sum(tabs[other][s]["test"]["det"][ib] for s in subs))
    ratios = []
    for _ in range(B):
        k = rng.integers(0, len(subs), len(subs)); ratios.append(b[k].mean() / max(a[k].mean(), 1e-9))
    return dict(fa_base=float(a.mean()), fa_other=float(b.mean()), ratio=float(b.mean() / a.mean()),
                ratio_ci=[float(x) for x in np.percentile(ratios, [2.5, 97.5])],
                wilcoxon_p=float(stats.wilcoxon(a, b).pvalue), patients_fewer_fa=int((b < a).sum()),
                patients=len(subs), detected_base=da, detected_other=db)


def main(cfg, out_name, pairs):
    rng = np.random.default_rng(SEED)
    tabs = {}
    for name, f in cfg.items():
        tabs[name] = per_patient_tables(pickle.loads((PROBS / f).read_bytes()))
        print(name, len(tabs[name]), "patients", flush=True)
    subs = sorted(set.intersection(*[set(t) for t in tabs.values()]))
    ref = tabs["EEG only (ear)"]
    res = {"patients": len(subs), "seizures_tune": float(sum(ref[s]["tune"]["nsz"] for s in subs)),
           "seizures_test": float(sum(ref[s]["test"]["nsz"] for s in subs)),
           "hours_test": float(sum(ref[s]["test"]["h"] for s in subs)), "calibrated": {}, "paired": {}}
    for name, tab in tabs.items():
        res["calibrated"][name] = {r: boot(tab, subs, rng, **kw) for r, kw in RULES.items()}
        print(name, {k: (round(v["sensitivity"], 3), round(v["fa_day"], 1)) for k, v in res["calibrated"][name].items()}, flush=True)
    for base, other in pairs:
        res["paired"][f"{other} vs {base}"] = {r: paired(tabs, subs, base, other, rng, **kw) for r, kw in RULES.items() if "sens" in r}
        print(other, "vs", base, {r: round(v["ratio"], 3) for r, v in res["paired"][f"{other} vs {base}"].items()}, flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / out_name).write_text(json.dumps(res, indent=1, default=float))
    print("saved", OUT / out_name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ablation", action="store_true"); a = ap.parse_args()
    E, EC, FULL = "EEG only (ear)", "EEG + ECG", "EEG + ECG + context + HR-excess"
    if a.ablation:
        main(ABL, "ablation.json", [(E, n) for n in ABL if n != E] +
             [(EC, "EEG + ECG + HR-excess"), (EC, "EEG + ECG + context"), ("EEG + ECG + context", FULL), ("EEG + ECG + HR-excess", FULL)])
    else:
        main(CFG, "calibrated.json", [(E, EC), (E, FULL)])
