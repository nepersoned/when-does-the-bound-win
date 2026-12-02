"""Calibration-size curve (reviewer request, post hoc): on the 32 hard job shops, choose the blend weight on n_cal solved
instances (random, 300 repetitions; n_cal = 1, 3, 6, 12, 31 = leave-one-out), evaluate on the others; k = 10.
Runs: ILS (100 runs) and CP-SAT incumbents (20 runs); bound: one-machine.
  python -I eval_w10_size.py
"""
import os, json, zlib, importlib.util
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
s = importlib.util.spec_from_file_location("w9", os.path.join(HERE, "eval_w9.py"))
import numpy as np, pandas as pd
src = open(os.path.join(HERE, "eval_w9.py"), encoding="utf-8").read().split('hi = pd.read_csv')[0]
g = {"__file__": os.path.join(HERE, "eval_w9.py"), "__name__": "w9"}; exec(src, g)
errs = g["errs"]; CS = g["CS"]
hi = pd.read_csv(os.path.join(HERE, "results_w6", "hard_index.csv")).set_index("inst")
cp = {json.loads(l)["instance"]: np.array(json.loads(l)["values"], float) for l in open(os.path.join(HERE, "results_w7", "cpsat_runs.jsonl"))}
rng = np.random.default_rng(5)
for label in ("ILS", "CP-SAT"):
    T = []
    for name in hi.index:
        v = np.load(os.path.join(HERE, "results_w6", f"hard_{name}.npy")) if label == "ILS" else cp[name]
        e = errs(v, float(hi.loc[name, "opt"]), float(hi.loc[name, "lb_strong"]), 10, f"sz_{label}_{name}")
        if e: T.append(e)
    n = len(T); bound = np.median([t["bound"] for t in T]); e5 = np.median([t["E5"] for t in T])
    print(f"{label}: n={n}, bound {bound:.3f}, E5 {e5:.3f}, min {np.median([t['min'] for t in T]):.3f}")
    for nc in (1, 3, 6, 12, n - 1):
        res = []
        for _ in range(300 if nc < n - 1 else 1):
            idx = [ [j for j in range(n) if j != i] for i in range(n)] if nc == n - 1 else None
            if nc == n - 1:
                errs_ = []; gains = []; cs = []
                for i in range(n):
                    ci = int(np.argmin(np.median(np.stack([T[j]["blend"] for j in idx[i]]), 0))); cs.append(CS[ci])
                    errs_.append(T[i]["blend"][ci]); gains.append(T[i]["E5"] - T[i]["blend"][ci])
                res.append((np.median(cs), np.median(errs_), np.median(gains), np.median([T[i]["bound"] - errs_[i] for i in range(n)])))
            else:
                p = rng.permutation(n); cal, te = p[:nc], p[nc:]
                ci = int(np.argmin(np.median(np.stack([T[j]["blend"] for j in cal]), 0)))
                res.append((CS[ci], np.median([T[j]["blend"][ci] for j in te]), np.median([T[j]["E5"] - T[j]["blend"][ci] for j in te]),
                            np.median([T[j]["bound"] - T[j]["blend"][ci] for j in te])))
        R = np.array(res)
        lo, hi_ = (np.percentile(R[:, 1], [10, 90]) if len(R) > 1 else (R[0, 1], R[0, 1]))
        print(f"  n_cal={nc:2d}: c {np.median(R[:,0]):.2f}, blend err {np.median(R[:,1]):.3f} (10-90%: {lo:.3f}-{hi_:.3f}), "
              f"gain vs E5 {np.median(R[:,2]):+.3f}, gain vs bound {np.median(R[:,3]):+.3f}, share of draws beating E5 {np.mean(R[:,2] > 0):.2f}")
