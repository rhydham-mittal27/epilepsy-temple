"""Paper A, step 3: official SzCORE event scoring (timescoring library; Dan et al., Epilepsia 2024)
on the LATER (test) data, at the shared thresholds calibrated on tuning data by calibrated.py.

SzCORE defaults: 30 s tolerance before onset, 60 s after offset, events < 90 s apart merged,
events > 5 min split, any overlap counts. The detector's binary output is the smoothed probability
(3 windows) above the calibrated threshold, each positive window covering its 4 s.

Usage (from epilepsy_sim/): uv run --with timescoring python detect/paper_a/szcore_eval.py
Output: detect/paper_a/results/szcore.json
"""
import sys, json, pickle
from pathlib import Path
import numpy as np
from timescoring.annotations import Annotation
from timescoring import scoring

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import calibrated as cal  # noqa: E402

WIN, SMOOTH = 4, 3
PAR = scoring.EventScoring.Parameters()


def score(data, thr):
    tp = fp = ref = 0; hours = 0.0
    for s, d in data.items():
        for p, t, szs, h in d["test"]["general"]:
            if not len(t):
                continue
            hours += h
            ps = np.convolve(p, np.ones(SMOOTH) / SMOOTH)[: len(p)]
            n = int(t[-1] + WIN) + 1
            mask = np.zeros(n, bool)
            for ti in np.asarray(t)[ps > thr]:
                mask[int(ti): int(ti) + WIN] = True
            refm = np.zeros(n, bool)
            for a, b in szs:
                refm[max(int(a), 0): min(int(np.ceil(b)), n)] = True
            r = scoring.EventScoring(Annotation(refm, 1), Annotation(mask, 1), PAR)
            tp += r.tp; fp += r.fp; ref += r.refTrue
    sens = tp / max(ref, 1); prec = tp / max(tp + fp, 1)
    f1 = 2 * sens * prec / (sens + prec) if sens + prec else 0.0
    return dict(sensitivity=sens, precision=prec, f1=f1, fp_per_24h=fp * 24 / max(hours, 1e-9), tp=int(tp), fp=int(fp), seizures=int(ref))


def main():
    CAL = json.loads((HERE / "results" / "calibrated.json").read_text())["calibrated"]
    out = {}
    for name, f in cal.CFG.items():
        data = pickle.loads((cal.PROBS / f).read_bytes())
        out[name] = {}
        for key, v in CAL[name].items():
            out[name][key] = {"threshold": v["threshold"], **score(data, v["threshold"])}
            r = out[name][key]
            print(f"{name:34s} {key:11s} thr {v['threshold']:.3f}: sens {r['sensitivity']:.0%} prec {r['precision']:.1%} "
                  f"F1 {r['f1']:.3f} FP/24h {r['fp_per_24h']:.1f}", flush=True)
    (HERE / "results" / "szcore.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
