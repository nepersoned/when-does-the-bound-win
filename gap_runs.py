"""GAP heuristic runs: 50 runs per solved instance of multi-start local search (shift + swap,
first improvement, penalty 1000 per unit of capacity excess). Output: data/gap/runs.jsonl.
  python -I gap_runs.py
"""
import os, json, time
import numpy as np
from numba import njit

DIR = "./data/gap"; PEN = 1000.0; RUNS = 50


@njit
def ls(c, w, b, a):
    m, n = c.shape; load = np.zeros(m)
    for j in range(n): load[a[j]] += w[a[j], j]
    def exc(l, i): return max(0.0, l - b[i])
    improved = True
    while improved:
        improved = False
        for j in range(n):                       # shift
            i0 = a[j]
            for i in range(m):
                if i == i0: continue
                d = c[i, j] - c[i0, j] + PEN * (exc(load[i] + w[i, j], i) - exc(load[i], i) + exc(load[i0] - w[i0, j], i0) - exc(load[i0], i0))
                if d < -1e-9:
                    load[i0] -= w[i0, j]; load[i] += w[i, j]; a[j] = i; i0 = i; improved = True
        for j in range(n):                       # swap
            for h in range(j + 1, n):
                i, g = a[j], a[h]
                if i == g: continue
                li = load[i] - w[i, j] + w[i, h]; lg = load[g] - w[g, h] + w[g, j]
                d = c[g, j] + c[i, h] - c[i, j] - c[g, h] + PEN * (exc(li, i) + exc(lg, g) - exc(load[i], i) - exc(load[g], g))
                if d < -1e-9:
                    load[i] = li; load[g] = lg; a[j] = g; a[h] = i; improved = True
    cost = 0.0; ex = 0.0
    for j in range(n): cost += c[a[j], j]
    for i in range(m): ex += exc(load[i], i)
    return cost, ex


def run(c, w, b, seed):
    m, n = c.shape; tries = 0
    while True:
        r = np.random.default_rng(seed * 1000 + tries); a = r.integers(0, m, n).astype(np.int64)
        cost, ex = ls(c, w, b, a); tries += 1
        if ex <= 1e-9: return cost, tries - 1
        if tries > 200: return np.nan, tries


if __name__ == "__main__":
    idx = [json.loads(l) for l in open(DIR + "/index.jsonl")]
    out = DIR + "/runs.jsonl"; done = {json.loads(l)["name"] for l in open(out)} if os.path.exists(out) else set()
    with open(out, "a") as fh:
        for rec in idx:
            if rec.get("opt") is None or rec["status"] != 0 or rec["name"] in done or not os.path.exists(f"{DIR}/{rec['name']}.npz"): continue
            z = np.load(f"{DIR}/{rec['name']}.npz"); c, w, b = z["c"], z["w"], z["b"]
            t0 = time.time(); res = [run(c, w, b, s) for s in range(RUNS)]
            vals = [float(v) for v, _ in res]; infeas = int(sum(t for _, t in res))
            o = dict(name=rec["name"], tag=rec["tag"], m=rec["m"], n=rec["n"], opt=rec["opt"], lp=rec["lp"], dual10=rec["dual10"], closed10=rec["closed10"],
                     values=vals, infeasible_restarts=infeas, sec=round(time.time() - t0, 1))
            assert np.nanmin(vals) >= rec["opt"] - 1e-6 and rec["lp"] <= rec["opt"] + 1e-6, rec["name"]
            fh.write(json.dumps(o) + "\n"); fh.flush()
            print(rec["name"], rec["opt"], np.nanmin(vals), np.nanmedian(vals), infeas, o["sec"], flush=True)
