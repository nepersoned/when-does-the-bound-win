"""MIP test bed: generalized assignment problem (minimisation), type-D generator (Chu & Beasley 1997 style):
r_ij ~ U[1,100], c_ij = 111 - r_ij + U[-10,10], b_i = floor(0.8 * sum_j r_ij / m). Solved with HiGHS (scipy.optimize.milp).
  python -I gap_gen.py test            # timing on a few sizes
  python -I gap_gen.py build N_SMALL N_LARGE   # generate and solve the test bed
"""
import os, sys, json, time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds, linprog
from scipy.sparse import lil_matrix

OUT = "./data/gap"; os.makedirs(OUT, exist_ok=True)


def gen(m, n, seed):
    r = np.random.default_rng(seed)
    w = r.integers(1, 101, (m, n)).astype(float)
    c = (111 - w + r.integers(-10, 11, (m, n))).astype(float)
    b = np.floor(0.8 * w.sum(1) / m)
    return c, w, b


def model(c, w, b):
    m, n = c.shape; N = m * n
    A = lil_matrix((n + m, N))
    for j in range(n):
        for i in range(m): A[j, i * n + j] = 1.0
    for i in range(m):
        for j in range(n): A[n + i, i * n + j] = w[i, j]
    lo = np.concatenate([np.ones(n), np.full(m, -np.inf)]); hi = np.concatenate([np.ones(n), b])
    return c.ravel(), LinearConstraint(A.tocsr(), lo, hi), N


def solve(c, w, b, limit):
    obj, cons, N = model(c, w, b)
    t0 = time.time()
    res = milp(obj, constraints=cons, integrality=np.ones(N), bounds=Bounds(0, 1), options=dict(time_limit=limit, disp=False))
    return dict(status=res.status, obj=float(res.fun) if res.x is not None else None, dual=float(getattr(res, "mip_dual_bound", np.nan)),
                gap=float(getattr(res, "mip_gap", np.nan)), sec=round(time.time() - t0, 2))


def lp_bound(c, w, b):
    obj, cons, N = model(c, w, b)
    A = cons.A; m, n = c.shape
    res = linprog(obj, A_ub=A[n:], b_ub=b, A_eq=A[:n], b_eq=np.ones(n), bounds=(0, 1), method="highs")
    return float(res.fun)


if __name__ == "__main__":
    if sys.argv[1] == "test":
        for (m, n) in [(5, 40), (5, 60), (10, 60), (5, 80), (10, 80)]:
            for seed in (1, 2):
                c, w, b = gen(m, n, 1000 * m + n + seed)
                s10 = solve(c, w, b, 10); full = solve(c, w, b, 120)
                print(m, n, seed, "10s:", s10["status"], round(s10["gap"], 4), "| 120s:", full["status"], full["obj"], round(full["gap"], 5), full["sec"], "| LP", round(lp_bound(c, w, b), 2), flush=True)
    elif sys.argv[1] == "build":
        sizes = json.loads(sys.argv[2])   # list of [m, n, count, tag]
        limit = float(sys.argv[3]) if len(sys.argv) > 3 else 600
        path = OUT + "/index.jsonl"; done = {json.loads(l)["name"] for l in open(path)} if os.path.exists(path) else set()
        with open(path, "a") as fh:
            for m, n, cnt, tag in sizes:
                for s in range(cnt):
                    name = f"gap_{tag}_{m}x{n}_{s}"
                    if name in done: continue
                    c, w, b = gen(m, n, 7919 * m + 104729 * n + s)
                    full = solve(c, w, b, limit)
                    rec = dict(name=name, tag=tag, m=m, n=n, seed=s, status=full["status"], opt=full["obj"], gap=full["gap"], sec=full["sec"])
                    if full["status"] == 0 and full["gap"] <= 1e-9:
                        s10 = solve(c, w, b, 10); rec.update(lp=lp_bound(c, w, b), dual10=s10["dual"], closed10=bool(s10["status"] == 0 and s10["gap"] <= 1e-9))
                        np.savez(f"{OUT}/{name}.npz", c=c, w=w, b=b)
                    fh.write(json.dumps(rec) + "\n"); fh.flush(); print(rec, flush=True)
