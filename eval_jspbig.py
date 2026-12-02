"""W2 (post-hoc): 20 job-shop instances x 200 runs of the same ILS heuristic, to follow the minimum to k = 50.
Questions: does the effective beta drift with k; does a power law (endpoint L) or a shifted endpoint theta > L fit the
decrease better when fitted on k <= 10 and checked at k = 20..50; where do E5 and E8 cross the bound as k grows.
Draws without replacement from the 200-run pool (k <= 50 is at most a quarter of the pool).
  FLOOR_DATA=./data/processed python -I eval_jspbig.py
"""
import os, json, math, zlib, importlib.util
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
V1 = _load("floor_v1")
import numpy as np, pandas as pd, torch
from scipy.optimize import minimize

DATA = os.environ.get("FLOOR_DATA", "./data/processed")
SRC = "./data/factory_runs/out_jsp_big.jsonl"
OUT = os.path.join(HERE, "results_w5"); os.makedirs(OUT, exist_ok=True)
KS = [2, 3, 5, 7, 10, 15, 20, 30, 50]
GS = [0.0, 0.03, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0]
REPS, C = 300, 0.588


def q(k, b):
    return (2 * (1 - 2 ** (-1 / k))) ** (1 / b)


def main():
    opt = pd.read_csv(os.path.join(DATA, "index_factory_lp.csv")).set_index("task_id")
    m1 = V1.FloorNet(); m1.load_state_dict(torch.load(os.path.join(HERE, "model_v1b.pt"))); m1.eval()
    rows, inst_rows = [], []
    for line in open(SRC):
        r = json.loads(line); tid = "jsp_" + r["instance"]
        if tid not in opt.index: print("no optimum for", tid); continue
        v = np.array(r["values"], float); L = float(opt.loc[tid, "opt"]); H = float(np.median(v) - L)
        lbs = float(opt.loc[tid, "lb_strong"])
        if H <= 0: continue
        inst_rows.append(dict(inst=r["instance"], n=len(v), H=H, pool_gap=(v.min() - L) / H, hit=float(np.mean(v <= L)),
                              g_strong=(L - lbs) / H, sec_per_run=r["seconds"] / r["runs"]))
        rng = np.random.default_rng(zlib.crc32(tid.encode()) + 21)
        for k in KS:
            y = v[np.argsort(rng.random((REPS, len(v))), 1)[:, :k]]; m = y.min(1)
            free = np.minimum(V1.nn_floor(m1, y)[:, 1], m) if k >= 5 else m
            rec = dict(inst=r["instance"], k=k, E1=float(np.median((m - L) / H)))
            for g in GS:
                LB = L - g * H
                rec[f"E5_{g}"] = float(np.median(np.abs(LB + C * (m - LB) - L) / H))
                rec[f"E8_{g}"] = float(np.median(np.abs(np.maximum(free, LB) - L) / H))
            rows.append(rec)
        print(r["instance"], "done", flush=True)
    I = pd.DataFrame(inst_rows); d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "jspbig.csv"), index=False)
    print("instances:", len(I)); print(I.round(3).to_string(index=False))
    print("median pool gap (min of 200 runs - L)/H:", round(I.pool_gap.median(), 3), " share of instances that hit L:", round(float(np.mean(I.hit > 0)), 3))
    e = d.groupby("k").E1.median()
    tab = pd.DataFrame({"obs": e, "beta_inv": [math.log(2 * (1 - 2 ** (-1 / k))) / math.log(x) for k, x in e.items()]})
    b5 = tab.loc[5, "beta_inv"]; tab["pred_from_k5"] = [q(k, b5) for k in tab.index]
    # fits on k <= 10: (i) power law, (ii) shifted endpoint theta + (1 - theta) q_k(beta)
    fk = [k for k in KS if k <= 10]
    f1 = minimize(lambda p: sum((math.log(q(k, math.exp(p[0]))) - math.log(e[k])) ** 2 for k in fk), [0.0])
    b1 = math.exp(f1.x[0])
    def m2(p, k): th = 1 / (1 + math.exp(-p[0])); return th + (1 - th) * q(k, math.exp(p[1]))
    f2 = min((minimize(lambda p: sum((math.log(m2(p, k)) - math.log(e[k])) ** 2 for k in fk), [a, b]) for a in (-3, -1, 0) for b in (0, 1)), key=lambda r: r.fun)
    th2 = 1 / (1 + math.exp(-f2.x[0])); b2 = math.exp(f2.x[1])
    tab["pred_powerlaw_k<=10"] = [q(k, b1) for k in tab.index]; tab["pred_endpoint_k<=10"] = [m2(f2.x, k) for k in tab.index]
    print(f"\npower law fit on k<=10: beta={b1:.2f}; endpoint fit: theta={th2:.3f}, beta={b2:.2f}")
    print(tab.round(3).to_string())
    tab.to_csv(os.path.join(OUT, "jspbig_curve.csv"))
    cr = []
    for k, g in d.groupby("k"):
        rec = dict(k=k)
        for est in ("E5", "E8"):
            errs = {gm: g[f"{est}_{gm}"].median() for gm in GS}
            win = [gm for gm in GS if errs[gm] < gm]
            rec[f"{est}_beats_bound_from"] = min(win) if win else None
        rec["min_beats_bound_from"] = round(float(e[k]), 3)
        cr.append(rec)
    print("\nsmallest gamma on the grid at which the estimator beats the bound (k grows)"); print(pd.DataFrame(cr).to_string(index=False))


if __name__ == "__main__":
    main()
