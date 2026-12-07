"""Paper A, step 4: supporting evidence, ear-adjacent scalp proxy (T7-P7, T8-P8) vs 18-channel cap.

CHB-MIT (23 children, leave-one-subject-out general models, threshold 0.5): per-patient results
from general.py (results_general/metrics.json, "per_subject"). Paired patient bootstrap (B = 5000)
of the sensitivity difference and of the false-alarm ratio; percentile CIs of each sensitivity.
Siena (14 adults): only pooled results were stored by siena.py, so seizure-level Wilson intervals.

Usage (from epilepsy_sim/): uv run python detect/paper_a/proxy_stats.py
Output: detect/paper_a/results/proxy.json
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DET = HERE.parent
B, SEED = 5000, 2026
PROXY, CAP = "Ear-hook both ears (2 ch) | normalised", "Full cap (18 ch) | normalised"


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def main():
    g = json.loads((DET / "results_general" / "metrics.json").read_text())["per_subject"]
    subs = sorted(set(g[PROXY]) & set(g[CAP]))
    arr = lambda cfg, k: np.array([g[cfg][s][k] for s in subs], float)
    dp, dc, n = arr(PROXY, "detected"), arr(CAP, "detected"), arr(PROXY, "seizures")
    fp, fc, h = arr(PROXY, "false_alarms"), arr(CAP, "false_alarms"), arr(PROXY, "hours")
    assert np.allclose(n, arr(CAP, "seizures")) and np.allclose(h, arr(CAP, "hours"))
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(B):
        k = rng.integers(0, len(subs), len(subs))
        sp, sc = dp[k].sum() / n[k].sum(), dc[k].sum() / n[k].sum()
        bs.append((sp, sc, sp - sc, fp[k].sum() / max(fc[k].sum(), 1e-9)))
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    chb = {"patients": len(subs), "seizures": int(n.sum()), "hours": float(h.sum()),
           "proxy_sens": dp.sum() / n.sum(), "proxy_sens_ci": [lo[0], hi[0]],
           "cap_sens": dc.sum() / n.sum(), "cap_sens_ci": [lo[1], hi[1]],
           "sens_diff": (dp.sum() - dc.sum()) / n.sum(), "sens_diff_ci": [lo[2], hi[2]],
           "proxy_fa_day": fp.sum() * 24 / h.sum(), "cap_fa_day": fc.sum() * 24 / h.sum(),
           "fa_ratio": fp.sum() / fc.sum(), "fa_ratio_ci": [lo[3], hi[3]]}
    s = json.loads((DET / "results_siena" / "metrics.json").read_text())["results"]
    sp, sc = s["Ear-hook, both ears (2 ch)"], s["Full cap (18 ch)"]
    siena = {"proxy_sens": sp["at_0.5"]["sensitivity"], "proxy_ci": wilson(sp["at_0.5"]["detected"], sp["at_0.5"]["seizures"]),
             "cap_sens": sc["at_0.5"]["sensitivity"], "cap_ci": wilson(sc["at_0.5"]["detected"], sc["at_0.5"]["seizures"]),
             "seizures": sp["at_0.5"]["seizures"],
             "proxy_fa_at_70": sp["fa_at_sens"]["70"], "cap_fa_at_70": sc["fa_at_sens"]["70"]}
    out = {"chbmit": chb, "siena": siena}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "proxy.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
