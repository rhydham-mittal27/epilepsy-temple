"""Paper A, verification: recompute every number quoted in the manuscript from the saved result
files and compare it with the value printed in the text (after the text's rounding).

Each check: (manuscript location, quoted value, value from results, source file). A check passes
if the result rounds to the quoted value at the quoted precision.

Usage (from epilepsy_sim/): uv run python detect/paper_a/verify_numbers.py
Output: detect/paper_a/results/verify_numbers.json (and a printed table); exit code 1 if any check fails.
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DET = HERE.parent
R = HERE / "results"
ld = lambda p: json.loads(Path(p).read_text())
cal, szc, prox = ld(R / "calibrated.json"), ld(R / "szcore.json"), ld(R / "proxy.json")
abl = ld(R / "ablation.json") if (R / "ablation.json").exists() else None
m = ld(DET / "results_seizeit2" / "metrics.json")
far = ld(DET / "results_seizeit2" / "fa_reduction.json")
st2 = ld(DET / "results_seizeit2" / "stage2.json")
E, EC, F = "EEG only (ear)", "EEG + ECG", "EEG + ECG + context + HR-excess"
C = cal["calibrated"]; P = cal["paired"]
rows = []


def chk(where, quoted, value, nd, src, scale=1.0):
    v = round(value * scale, nd)
    ok = abs(v - quoted) < 10 ** (-nd) / 2 + 1e-12
    rows.append(dict(where=where, quoted=quoted, recomputed=v, ok=ok, source=src))


# dataset
d = m["dataset"]
chk("Methods: SeizeIT2 patients", 125, d["patients"], 0, "results_seizeit2/metrics.json")
chk("Methods: SeizeIT2 seizures", 883, d["seizures"], 0, "results_seizeit2/metrics.json")
chk("Methods: SeizeIT2 hours", 11626, d["hours"], 0, "results_seizeit2/metrics.json")
chk("Calibrated: patients", 71, cal["patients"], 0, "calibrated.json")
chk("Calibrated: tuning seizures", 154, cal["seizures_tune"], 0, "calibrated.json")
chk("Calibrated: test seizures", 649, cal["seizures_test"], 0, "calibrated.json")
chk("Calibrated: test hours", 4346, cal["hours_test"], 0, "calibrated.json")
# Table I
tab = {E: [("sens>=0.5", 41, 30, 54, 61, 40, 114), ("sens>=0.7", 69, 49, 80, 234, 115, 423), ("fa<=5/day", 11, 4, 17, 3.9, 1.4, 5.3)],
       EC: [("sens>=0.5", 41, 29, 59, 46, 24, 87), ("sens>=0.7", 59, 46, 80, 135, 90, 422), ("fa<=5/day", 18, 11, 30, 3.0, 2.4, 6.7)],
       F: [("sens>=0.5", 44, 31, 60, 34, 16, 64), ("sens>=0.7", 65, 50, 80, 131, 71, 223), ("fa<=5/day", 24, 14, 39, 3.5, 3.1, 6.2)]}
for n, lst in tab.items():
    for r, s, slo, shi, fa, flo, fhi in lst:
        c = C[n][r]; nd = 1 if fa < 10 else 0
        chk(f"Table I {n} {r} sens", s, c["sensitivity"], 0, "calibrated.json", 100)
        chk(f"Table I {n} {r} sens CI lo", slo, c["sens_ci"][0], 0, "calibrated.json", 100)
        chk(f"Table I {n} {r} sens CI hi", shi, c["sens_ci"][1], 0, "calibrated.json", 100)
        chk(f"Table I {n} {r} FA/day", fa, c["fa_day"], nd, "calibrated.json")
        chk(f"Table I {n} {r} FA CI lo", flo, c["fa_ci"][0], 1 if flo < 10 else 0, "calibrated.json")
        chk(f"Table I {n} {r} FA CI hi", fhi, c["fa_ci"][1], 1 if fhi < 10 else 0, "calibrated.json")
# paired
for n, ratio, lo, hi, fewer, det_o in [(EC, 0.72, 0.64, 0.82, 54, 269), (F, 0.55, 0.47, 0.66, 62, 287)]:
    p = P[f"{n} vs {E}"]["sens>=0.5"]
    chk(f"Paired {n} ratio", ratio, p["ratio"], 2, "calibrated.json")
    chk(f"Paired {n} ratio CI lo", lo, p["ratio_ci"][0], 2, "calibrated.json")
    chk(f"Paired {n} ratio CI hi", hi, p["ratio_ci"][1], 2, "calibrated.json")
    chk(f"Paired {n} patients fewer FA", fewer, p["patients_fewer_fa"], 0, "calibrated.json")
    chk(f"Paired {n} seizures detected", det_o, p["detected_other"], 0, "calibrated.json")
    chk(f"Paired {n} base seizures detected", 265, p["detected_base"], 0, "calibrated.json")
chk("Paired EEG+ECG Wilcoxon p (x1e-6)", 8.5, P[f"{EC} vs {E}"]["sens>=0.5"]["wilcoxon_p"], 1, "calibrated.json", 1e6)
chk("Paired full Wilcoxon p (x1e-10)", 1.8, P[f"{F} vs {E}"]["sens>=0.5"]["wilcoxon_p"], 1, "calibrated.json", 1e10)
chk("Paired 60% EEG+ECG ratio", 0.77, P[f"{EC} vs {E}"]["sens>=0.6"]["ratio"], 2, "calibrated.json")
chk("Paired 60% full ratio", 0.63, P[f"{F} vs {E}"]["sens>=0.6"]["ratio"], 2, "calibrated.json")
rows.append(dict(where="Paired 60% both p < 1e-5", quoted="<1e-5", ok=max(P[f"{n} vs {E}"]["sens>=0.6"]["wilcoxon_p"] for n in (EC, F)) < 1e-5,
                 recomputed=max(P[f"{n} vs {E}"]["sens>=0.6"]["wilcoxon_p"] for n in (EC, F)), source="calibrated.json"))
chk("Paired 70% EEG+ECG detected", 381, P[f"{EC} vs {E}"]["sens>=0.7"]["detected_other"], 0, "calibrated.json")
chk("Paired 70% EEG detected", 450, P[f"{EC} vs {E}"]["sens>=0.7"]["detected_base"], 0, "calibrated.json")
# SzCORE table
for n, r, s, pr, f1, fp in [(E, "sens>=0.5", 54, 3.6, 0.067, 50.3), (E, "fa<=5/day", 12, 10.4, 0.113, 3.7),
                            (EC, "sens>=0.5", 55, 4.9, 0.090, 37.3), (EC, "fa<=5/day", 21, 20.3, 0.204, 2.8),
                            (F, "sens>=0.5", 55, 6.2, 0.112, 28.7), (F, "fa<=5/day", 27, 22.6, 0.245, 3.2)]:
    z = szc[n][r]
    chk(f"Table III (SzCORE) {n} {r} sens", s, z["sensitivity"], 0, "szcore.json", 100)
    chk(f"Table III (SzCORE) {n} {r} precision", pr, z["precision"], 1, "szcore.json", 100)
    chk(f"Table III (SzCORE) {n} {r} F1", f1, z["f1"], 3, "szcore.json")
    chk(f"Table III (SzCORE) {n} {r} FP/24h", fp, z["fp_per_24h"], 1, "szcore.json")
# matched sensitivity (secondary, 125 patients)
mt = m["matched"]
for k, q in zip(("0.5", "0.6", "0.7"), (18, 24, 31)):
    chk(f"Secondary: ECG reduction at {k}", q, 1 - mt[EC][k] / mt[E][k], 0, "results_seizeit2/metrics.json", 100)
for k, q in zip(("0.5", "0.6", "0.7"), (62, 43, 47)):
    chk(f"Secondary: full reduction at {k}", q, 1 - mt[F][k] / mt[E][k], 0, "results_seizeit2/metrics.json", 100)
for k, q in zip(("0.5", "0.6", "0.7"), (39.6, 92.5, 154.9)):
    chk(f"Secondary: full FA/day at {k}", q, mt[F][k], 1, "results_seizeit2/metrics.json")
chk("Secondary: HR-excess vs EEG+ECG at 50% (reduction)", 42, 1 - mt["EEG + ECG + HR-excess"]["0.5"] / mt[EC]["0.5"], 0, "results_seizeit2/metrics.json", 100)
ps = m["per_subject"]
fewer = sum(ps[EC][s]["fa_per_24h"] < ps[E][s]["fa_per_24h"] for s in ps[E])
chk("Secondary: patients with fewer FA, EEG+ECG vs EEG (threshold 0.5)", 115, fewer, 0, "results_seizeit2/metrics.json per_subject")
# proxy
c = prox["chbmit"]; s = prox["siena"]
for where, q, v, nd, sc in [("CHB-MIT proxy sens", 88, c["proxy_sens"], 0, 100), ("CHB-MIT proxy CI lo", 78, c["proxy_sens_ci"][0], 0, 100),
                            ("CHB-MIT proxy CI hi", 95, c["proxy_sens_ci"][1], 0, 100), ("CHB-MIT cap sens", 85, c["cap_sens"], 0, 100),
                            ("CHB-MIT cap CI lo", 73, c["cap_sens_ci"][0], 0, 100), ("CHB-MIT cap CI hi", 94, c["cap_sens_ci"][1], 0, 100),
                            ("CHB-MIT diff", 2.7, c["sens_diff"], 1, 100), ("CHB-MIT diff CI lo", -1.7, c["sens_diff_ci"][0], 1, 100),
                            ("CHB-MIT diff CI hi", 7.4, c["sens_diff_ci"][1], 1, 100), ("CHB-MIT FA ratio", 1.67, c["fa_ratio"], 2, 1),
                            ("CHB-MIT FA ratio CI lo", 1.54, c["fa_ratio_ci"][0], 2, 1), ("CHB-MIT FA ratio CI hi", 1.89, c["fa_ratio_ci"][1], 2, 1),
                            ("CHB-MIT proxy FA/day", 382, c["proxy_fa_day"], 0, 1), ("CHB-MIT cap FA/day", 229, c["cap_fa_day"], 0, 1),
                            ("Siena proxy sens", 96, s["proxy_sens"], 0, 100), ("Siena proxy CI lo", 86, s["proxy_ci"][0], 0, 100),
                            ("Siena proxy CI hi", 99, s["proxy_ci"][1], 0, 100), ("Siena cap sens", 91, s["cap_sens"], 0, 100),
                            ("Siena cap CI lo", 80, s["cap_ci"][0], 0, 100), ("Siena cap CI hi", 97, s["cap_ci"][1], 0, 100),
                            ("Siena proxy FA/day at 70%", 60, s["proxy_fa_at_70"], 0, 1), ("Siena cap FA/day at 70%", 23, s["cap_fa_at_70"], 0, 1)]:
    chk("Proxy: " + where, q, v, nd, "proxy.json", sc)
# exploratory use cases (threshold sweep on test data)
cv = far["stack"] if False else None
key = [k for k in far["target_seizures"] if k.startswith("125 pts | dedicated convulsive")][0]
chk("Exploratory: convulsive mode, seizures", 55, far["target_seizures"][key]["seizures"], 0, "results_seizeit2/fa_reduction.json")
chk("Exploratory: convulsive mode, % at <=1 FA/day", 87, far["target_seizures"][key]["sens_at_budget"]["1"], 0, "results_seizeit2/fa_reduction.json", 100)
tc = far["target_seizures"]["best general | focal-to-bilateral tonic-clonic"]
chk("Exploratory: later tonic-clonic seizures", 22, tc["seizures"], 0, "results_seizeit2/fa_reduction.json")
chk("Exploratory: later tonic-clonic detected at <=5 (%)", 100, tc["sens_at_budget"]["5"], 0, "results_seizeit2/fa_reduction.json", 100)
v = st2["theta0=0.5 | delay=10s | personal w=20"]
chk("Exploratory: verifier all <=1", 19, v["all"]["sens_at_budget"]["1"], 0, "results_seizeit2/stage2.json", 100)
chk("Exploratory: verifier responders <=1", 39, v["responders"]["sens_at_budget"]["1"], 0, "results_seizeit2/stage2.json", 100)
chk("Exploratory: verifier responders <=5", 64, v["responders"]["sens_at_budget"]["5"], 0, "results_seizeit2/stage2.json", 100)
# ablation (if run)
if abl:
    A = abl["calibrated"]
    AP = abl["paired"]
    H, X = "EEG + ECG + HR-excess", "EEG + ECG + context"
    T = [(f"{H} vs {EC}", [(0.87, .75, 1.01, 278, 269), (0.91, .80, 1.05, 353, 340), (1.24, 1.08, 1.46, 435, 381)]),
         (f"{X} vs {EC}", [(0.70, .66, .75, 266, 269), (0.85, .81, .90, 345, 340), (0.93, .89, .98, 387, 381)]),
         (f"{F} vs {X}", [(1.09, .98, 1.28, 287, 266), (0.95, .84, 1.08, 357, 345), (1.10, .98, 1.26, 425, 387)]),
         (f"{F} vs {H}", [(0.89, .83, .96, 287, 278), (0.90, .86, .95, 357, 353), (0.83, .78, .87, 425, 435)])]
    for key, vals in T:
        for r, (ra, lo, hi, d1, d0) in zip(["sens>=0.5", "sens>=0.6", "sens>=0.7"], vals):
            x = AP[key][r]
            chk(f"Table II (ablation) {key} {r} ratio", ra, x["ratio"], 2, "ablation.json")
            chk(f"Table II (ablation) {key} {r} CI lo", lo, x["ratio_ci"][0], 2, "ablation.json")
            chk(f"Table II (ablation) {key} {r} CI hi", hi, x["ratio_ci"][1], 2, "ablation.json")
            chk(f"Table II (ablation) {key} {r} detected", d1, x["detected_other"], 0, "ablation.json")
            chk(f"Table II (ablation) {key} {r} detected ref", d0, x["detected_base"], 0, "ablation.json")
    chk("Ablation text: HR-excess fewer FA 50%", 56, AP[f"{H} vs {EC}"]["sens>=0.5"]["patients_fewer_fa"], 0, "ablation.json")
    chk("Ablation text: HR-excess fewer FA 60%", 58, AP[f"{H} vs {EC}"]["sens>=0.6"]["patients_fewer_fa"], 0, "ablation.json")
    rows.append(dict(where="Ablation text: HR-excess Wilcoxon p<1e-6 at 50/60%", quoted="<1e-6",
                     recomputed=[AP[f"{H} vs {EC}"][r]["wilcoxon_p"] for r in ("sens>=0.5", "sens>=0.6")],
                     ok=all(AP[f"{H} vs {EC}"][r]["wilcoxon_p"] < 1e-6 for r in ("sens>=0.5", "sens>=0.6")), source="ablation.json"))
lk = ld(R / "leakage_checks.json") if (R / "leakage_checks.json").exists() else None
if lk and "6_without_first_5min_of_test_recordings" in lk:
    W = lk["6_without_first_5min_of_test_recordings"]
    for key, (ra, lo, hi) in [(f"{EC} vs {E}", (0.73, .65, .82)), (f"{F} vs {E}", (0.57, .48, .68))]:
        chk(f"Warm-up check {key} ratio", ra, W[key]["ratio"], 2, "leakage_checks.json")
        chk(f"Warm-up check {key} CI lo", lo, W[key]["ratio_ci"][0], 2, "leakage_checks.json")
        chk(f"Warm-up check {key} CI hi", hi, W[key]["ratio_ci"][1], 2, "leakage_checks.json")
    chk("Warm-up: test seizures starting in first 5 min", 25, lk["5_warmup_exposure"]["onset_within_first_5min_of_recording"], 0, "leakage_checks.json")

bad = [r for r in rows if not r["ok"]]
(R / "verify_numbers.json").write_text(json.dumps({"checks": len(rows), "failed": len(bad), "rows": rows}, indent=1, default=str))
for r in rows:
    print(("OK  " if r["ok"] else "FAIL"), f"{r['where']:58s} quoted {r['quoted']!s:>8}  recomputed {r['recomputed']!s:>8}  ({r['source']})")
print(f"\n{len(rows) - len(bad)}/{len(rows)} checks passed")
sys.exit(1 if bad else 0)
