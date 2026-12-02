"""Strong lower bounds: RCPSP time-indexed LP relaxation, JSP one-machine preemptive relaxation.
  python -I bounds_lp.py
Writes processed/index_factory_lp.csv (adds lb_strong, lb_sec).
"""
import os, sys, math, time, heapq, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("fg", os.path.join(HERE, "factory_gen.py"))
FG = importlib.util.module_from_spec(_s); _s.loader.exec_module(FG)
import numpy as np, pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

LOC = "./data"
DATA = os.environ.get("FLOOR_DATA", LOC + "/processed")


def rcpsp_lp(inst, T):
    n, dur, req, cap = inst["n"], inst["dur"], inst["req"], inst["cap"]
    order = FG.topo(inst)
    es = [0] * n
    for j in order:
        for s in inst["succ"][j]:
            es[s] = max(es[s], es[j] + dur[j])
    tl = [0] * n                                   # longest path from j to the end, including dur[j]
    for j in reversed(order):
        tl[j] = dur[j] + max((tl[s] for s in inst["succ"][j]), default=0)
    ls = [T - tl[j] for j in range(n)]
    if any(ls[j] < es[j] for j in range(n)):
        return None
    idx = {}; var = []
    for j in range(n):
        for t in range(es[j], ls[j] + 1):
            idx[(j, t)] = len(var); var.append((j, t))
    nv = len(var)
    rows, cols, vals, b_ub = [], [], [], []
    r = 0
    for i in range(n):                             # disaggregated precedence: S_j(<=tau) <= S_i(<=tau - p_i)
        for j in inst["succ"][i]:
            for tau in range(es[j], ls[j] + 1):
                for t in range(es[j], tau + 1):
                    rows.append(r); cols.append(idx[(j, t)]); vals.append(1.0)
                for t in range(es[i], min(tau - dur[i], ls[i]) + 1):
                    rows.append(r); cols.append(idx[(i, t)]); vals.append(-1.0)
                b_ub.append(0.0); r += 1
    for k, c in enumerate(cap):                    # resources per period
        for u in range(T):
            any_ = False
            for j in range(n):
                q = req[j][k]
                if q == 0 or dur[j] == 0:
                    continue
                for t in range(max(es[j], u - dur[j] + 1), min(ls[j], u) + 1):
                    rows.append(r); cols.append(idx[(j, t)]); vals.append(float(q)); any_ = True
            if any_:
                b_ub.append(float(c)); r += 1
    A_ub = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    er, ec = [], []
    for v, (j, t) in enumerate(var):
        er.append(j); ec.append(v)
    A_eq = coo_matrix((np.ones(nv), (er, ec)), shape=(n, nv)).tocsr()
    end = order[-1] if not inst["succ"][order[-1]] else n - 1
    c = np.zeros(nv)
    for v, (j, t) in enumerate(var):
        if j == n - 1:
            c[v] = t
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.ones(n), bounds=(0, 1), method="highs")
    return res.fun if res.status == 0 else None


def one_machine(inst):
    jobs = inst["jobs"]; best = 0
    ops = {}
    for j, job in enumerate(jobs):
        tot = sum(p for _, p in job); pre = 0
        for k, (m, p) in enumerate(job):
            ops.setdefault(m, []).append((pre, p, tot - pre - p))
            pre += p
    for m, L in ops.items():                       # preemptive Jackson: largest tail first
        L = sorted(L); t = 0; i = 0; heap = []; val = 0
        while i < len(L) or heap:
            if not heap and t < L[i][0]:
                t = L[i][0]
            while i < len(L) and L[i][0] <= t:
                r, p, q = L[i]; heapq.heappush(heap, [-q, p]); i += 1
            negq, p = heapq.heappop(heap)
            nxt = L[i][0] if i < len(L) else math.inf
            run = min(p, nxt - t)
            t += run; p -= run
            if p > 0:
                heapq.heappush(heap, [negq, p])
            else:
                val = max(val, t - negq)
        best = max(best, val)
    return best


def main():
    idx = pd.read_csv(os.path.join(DATA, "index_factory.csv")); out = []
    for _, t in idx.iterrows():
        t0 = time.time()
        if t.family == "rcpsp":
            inst = FG.read_sm(os.path.join(LOC, "j30", t.task_id.replace("rcpsp_", "") + ".sm"))
            T = int(np.load(os.path.join(DATA, "factory_tasks", t.task_id + ".npy")).max())  # worst stored run: any one run gives it
            lpv = rcpsp_lp(inst, T)
            new = max(int(t.lb), math.ceil(lpv - 1e-6)) if lpv is not None else int(t.lb)
        else:
            inst = FG.read_jsp(os.path.join(LOC, "jsp_sel", t.task_id.replace("jsp_", "") + ".json"))
            new = max(int(t.lb), one_machine(inst)); lpv = np.nan
        assert new <= t.opt + 1e-9, (t.task_id, new, t.opt)
        out.append(dict(task_id=t.task_id, lb_strong=new, lp_value=lpv, lb_sec=round(time.time() - t0, 3)))
        if len(out) % 50 == 0:
            print(len(out), flush=True)
    d = idx.merge(pd.DataFrame(out), on="task_id"); d.to_csv(os.path.join(DATA, "index_factory_lp.csv"), index=False)
    for fam, g in d.groupby("family"):
        o = ((g.opt - g.lb) / g.opt); s = ((g.opt - g.lb_strong) / g.opt)
        print(fam, len(g), "| rel gap old median/mean", round(o.median(), 4), round(o.mean(), 4),
              "| strong", round(s.median(), 4), round(s.mean(), 4),
              "| LB=opt old", round((g.lb == g.opt).mean(), 3), "strong", round((g.lb_strong == g.opt).mean(), 3),
              "| sec median", round(g.lb_sec.median(), 3), "max", round(g.lb_sec.max(), 2))


if __name__ == "__main__":
    main()
