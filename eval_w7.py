"""W7 analysis: does a calibrated blend of the solver's bound and the solver's incumbents estimate the optimum better than
the solver's own bound (or incumbent)? 32 hard job shops, 20 CP-SAT runs (10 s, 1 worker, different seeds) each.
k runs are drawn (without replacement, 200 draws); m = best incumbent, LB = best bound of the k runs.
Errors in % of the optimum, |Lhat - L| / L. The weight c of LB + c (m - LB) is chosen on solved instances:
  LOO: on the other 31 hard instances; 20%: on a random fifth (200 splits), error on the rest.
  python -I eval_w7.py
"""
import os, json, zlib, importlib.util
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
V1 = _load("floor_v1")
import numpy as np, pandas as pd, torch

LOC = "./data"
opt = json.load(open(LOC + "/jsp_hard_optima.json"))
m1 = V1.FloorNet(); m1.load_state_dict(torch.load(os.path.join(HERE, "model_v1b.pt"))); m1.eval()
CS = np.round(np.linspace(0, 1, 101), 3); REPS = 200; rng = np.random.default_rng(77)
recs = [json.loads(l) for l in open(os.path.join(HERE, "results_w7", "cpsat_runs.jsonl"))]


def boot(x):
    x = np.asarray(x); i = rng.integers(0, len(x), (2000, len(x))); return np.percentile(np.median(x[i], 1), [2.5, 97.5])


rows = []
for k in (1, 5, 10):
    per = []
    for r in recs:
        L = float(opt[r["instance"]]); v = np.array(r["values"], float); b = np.array(r["bounds"], float)
        rr = np.random.default_rng(zlib.crc32(r["instance"].encode()) + k)
        idx = np.argsort(rr.random((REPS, len(v))), 1)[:, :k]
        y = v[idx]; m = y.min(1); LB = np.ceil(b[idx].max(1) - 1e-6)
        e = lambda x: float(np.median(np.abs(np.minimum(np.maximum(x, LB), m) - L) / L * 100))
        rec = dict(inst=r["instance"], bound=e(LB), incumbent=e(m), blend=np.array([e(LB + c * (m - LB)) for c in CS]),
                   solver_gap=float(np.median((m - LB) / m * 100)), true_gap=float(np.median((m - L) / m * 100)),
                   closed=float(np.mean(LB >= L)))
        rec["E8"] = e(np.minimum(V1.nn_floor(m1, y)[:, 1], m)) if k >= 5 else np.nan
        per.append(rec)
    n = len(per); B = lambda key: np.array([p[key] for p in per])
    loo = np.array([per[i]["blend"][np.argmin(np.median(np.stack([per[j]["blend"] for j in range(n) if j != i]), 0))] for i in range(n)])
    c_loo = [CS[np.argmin(np.median(np.stack([per[j]["blend"] for j in range(n) if j != i]), 0))] for i in range(n)]
    sp = []
    for _ in range(200):
        p_ = rng.permutation(n); cal, te = p_[:max(1, round(0.2 * n))], p_[max(1, round(0.2 * n)):]
        ci = np.argmin(np.median(np.stack([per[j]["blend"] for j in cal]), 0))
        sp.append((CS[ci], np.median([per[j]["blend"][ci] for j in te]), np.median([per[j]["bound"] for j in te])))
    sp = np.array(sp)
    diff = loo - B("bound"); lo, hi = boot(diff)
    rows.append(dict(k=k, n=n, closed_by_bound=round(float(np.mean(B("closed"))), 3), solver_gap=round(float(np.median(B("solver_gap"))), 2),
                     true_gap=round(float(np.median(B("true_gap"))), 2), bound=round(float(np.median(B("bound"))), 2),
                     incumbent=round(float(np.median(B("incumbent"))), 2), E8=round(float(np.nanmedian(B("E8"))), 2) if k >= 5 else None,
                     blend_LOO=round(float(np.median(loo)), 2), c_LOO=round(float(np.median(c_loo)), 2),
                     LOO_minus_bound=f"{np.median(diff):+.2f} [{lo:+.2f},{hi:+.2f}]",
                     blend_20pct=round(float(np.median(sp[:, 1])), 2), c_20pct=round(float(np.median(sp[:, 0])), 2),
                     bound_20pct_testmedian=round(float(np.median(sp[:, 2])), 2),
                     oracle_c=round(float(np.median([p["blend"].min() for p in per])), 2)))
    print("k", k, "done", flush=True)
d = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("errors in % of the optimum (median over instances)"); print(d.to_string(index=False))
d.to_csv(os.path.join(HERE, "results_w7", "summary.csv"), index=False)
