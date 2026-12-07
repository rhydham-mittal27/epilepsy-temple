"""Paper A, step 5: Fig. 2 (calibrated results with patient-level CIs) and Fig. 3 (paired per-patient comparison).

Usage (from epilepsy_sim/): uv run python detect/paper_a/figures.py   (after calibrated.py)
Output: detect/paper_a/results/figs/fig_calibrated.pdf, fig_paired.pdf
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import calibrated as rs  # noqa: E402

FIG = HERE / "results" / "figs"; FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "results" / "calibrated.json").read_text())
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
COL = {"EEG only (ear)": "#9c9c9c", "EEG + ECG": "#257de0", "EEG + ECG + context + HR-excess": "#1757ac"}
LAB = {"EEG only (ear)": "BTE EEG", "EEG + ECG": "BTE EEG + ECG", "EEG + ECG + context + HR-excess": "+ context + HR-excess"}

# Fig A: calibrated FA/day (target sensitivity) and sensitivity within budgets, with 95% CIs
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.4))
xs = np.arange(3); w = 0.26
for j, (name, c) in enumerate(COL.items()):
    cal = R["calibrated"][name]
    v = [cal[f"sens>={t}"] for t in (0.5, 0.6, 0.7)]
    y = [x["fa_day"] for x in v]; lo = [x["fa_day"] - x["fa_ci"][0] for x in v]; hi = [x["fa_ci"][1] - x["fa_day"] for x in v]
    ax[0].bar(xs + (j - 1) * w, y, w, color=c, label=LAB[name], yerr=[lo, hi], capsize=2, error_kw=dict(lw=0.7))
    b = [cal[f"fa<={B}/day"] for B in (1, 5, 20)]
    y = [100 * x["sensitivity"] for x in b]; lo = [100 * (x["sensitivity"] - x["sens_ci"][0]) for x in b]; hi = [100 * (x["sens_ci"][1] - x["sensitivity"]) for x in b]
    ax[1].bar(xs + (j - 1) * w, y, w, color=c, yerr=[lo, hi], capsize=2, error_kw=dict(lw=0.7))
ax[0].set_xticks(xs, ["50%", "60%", "70%"]); ax[0].set_xlabel("target sensitivity (set on tuning data)"); ax[0].set_ylabel("false alarms / day (later data)")
ax[1].set_xticks(xs, ["≤1/day", "≤5/day", "≤20/day"]); ax[1].set_xlabel("false-alarm budget (set on tuning data)"); ax[1].set_ylabel("seizures detected (%)")
ax[0].set_title("(a) Calibrated false alarms", loc="left", fontsize=8.5, fontweight="bold")
ax[1].set_title("(b) Calibrated sensitivity within budgets", loc="left", fontsize=8.5, fontweight="bold")
ax[0].legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "fig_calibrated.pdf"); plt.close(fig)

# Fig B: paired per-patient FA/day at the 50% calibrated threshold
tabs = {n: rs.per_patient_tables(pickle.loads((rs.PROBS / f).read_bytes())) for n, f in rs.CFG.items()}
subs = sorted(set.intersection(*[set(t) for t in tabs.values()]))
base = "EEG only (ear)"
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5))
for k, other in enumerate(["EEG + ECG", "EEG + ECG + context + HR-excess"]):
    ia, ib = rs.pick_thr(tabs[base], subs, target=0.5), rs.pick_thr(tabs[other], subs, target=0.5)
    a = np.array([tabs[base][s]["test"]["fa"][ia] * 24 / tabs[base][s]["test"]["h"] for s in subs])
    b = np.array([tabs[other][s]["test"]["fa"][ib] * 24 / tabs[other][s]["test"]["h"] for s in subs])
    a1, b1 = np.maximum(a, 0.5), np.maximum(b, 0.5)
    ax[k].scatter(a1, b1, s=9, color=COL[other], alpha=0.8, edgecolor="none")
    m = max(a1.max(), b1.max()) * 1.3
    ax[k].plot([0.1, m], [0.1, m], color="#9c9c9c", lw=0.8, ls="--")
    ax[k].set_xscale("log"); ax[k].set_yscale("log"); lo_ = min(a1.min(), b1.min()) * 0.7; ax[k].set_xlim(lo_, m); ax[k].set_ylim(lo_, m)
    p = R["paired"][f"{other} vs {base}"]["sens>=0.5"]
    ax[k].set_title(f"({'cd'[k]}) {LAB[other]}: fewer FA in {p['patients_fewer_fa']}/{p['patients']}",
                    loc="left", fontsize=8, fontweight="bold")
    ax[k].set_xlabel("BTE EEG only: FA/day"); ax[k].set_ylabel(f"{LAB[other]}: FA/day")
    ax[k].text(0.03, 0.92, f"ratio {p['ratio']:.2f} [{p['ratio_ci'][0]:.2f}–{p['ratio_ci'][1]:.2f}]\nWilcoxon p = {p['wilcoxon_p']:.1e}",
               transform=ax[k].transAxes, fontsize=7, va="top")
fig.tight_layout(); fig.savefig(FIG / "fig_paired.pdf"); plt.close(fig)
print("figures saved to", FIG)
