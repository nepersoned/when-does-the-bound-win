"""W3 (post-hoc): time-limited CP-SAT dual bounds for the scheduling test beds, placed on the map as gamma_real.
JSP (57 closed instances) and RCPSP j30 tasks with H > 0. Time limits 1 s and 10 s, 8 search workers.
Horizon: RCPSP = worst stored run (as for the LP); JSP = sum of all durations.
  FLOOR_DATA=./data/processed python -I bounds_cpsat.py
"""
import os, time, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("fg", os.path.join(HERE, "factory_gen.py"))
FG = importlib.util.module_from_spec(_s); _s.loader.exec_module(FG)
import numpy as np, pandas as pd
from ortools.sat.python import cp_model

LOC = "./data"
DATA = os.environ.get("FLOOR_DATA", LOC + "/processed")
LIMITS = (1.0, 10.0)


def solve(model, obj, limit):
    s = cp_model.CpSolver(); s.parameters.max_time_in_seconds = limit; s.parameters.num_workers = 8
    s.parameters.random_seed = 1
    t0 = time.time(); st = s.Solve(model)
    ub = s.ObjectiveValue() if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else np.nan
    return float(np.ceil(s.BestObjectiveBound() - 1e-6)), ub, s.StatusName(st), time.time() - t0


def jsp_model(inst):
    m = cp_model.CpModel(); H = sum(p for job in inst["jobs"] for _, p in job)
    mk = m.NewIntVar(0, H, "mk"); per_m = {}
    for j, job in enumerate(inst["jobs"]):
        prev = None
        for o, (mc, p) in enumerate(job):
            s = m.NewIntVar(0, H, ""); e = m.NewIntVar(0, H, "")
            per_m.setdefault(mc, []).append(m.NewIntervalVar(s, p, e, ""))
            if prev is not None: m.Add(s >= prev)
            prev = e
        m.Add(mk >= prev)
    for iv in per_m.values(): m.AddNoOverlap(iv)
    m.Minimize(mk); return m, mk


def rcpsp_model(inst, T):
    m = cp_model.CpModel(); n = inst["n"]
    S = [m.NewIntVar(0, T, "") for _ in range(n)]; E = []
    ivs = []
    for j in range(n):
        e = m.NewIntVar(0, T, ""); E.append(e); ivs.append(m.NewIntervalVar(S[j], inst["dur"][j], e, ""))
    for a in range(n):
        for b in inst["succ"][a]: m.Add(S[b] >= E[a])
    for r, cap in enumerate(inst["cap"]):
        use = [(ivs[j], inst["req"][j][r]) for j in range(n) if inst["req"][j][r] > 0]
        if use: m.AddCumulative([u[0] for u in use], [u[1] for u in use], cap)
    mk = m.NewIntVar(0, T, "mk"); m.AddMaxEquality(mk, E); m.Minimize(mk); return m, mk


def main():
    idx = pd.read_csv(os.path.join(DATA, "index_factory_lp.csv")); out = []
    for t in idx.itertuples():
        v = np.load(os.path.join(DATA, "factory_tasks", t.task_id + ".npy")).astype(float)
        H = float(np.median(v) - t.opt)
        if t.family == "rcpsp":
            if H <= 0: continue
            inst = FG.read_sm(os.path.join(LOC, "j30", t.task_id.replace("rcpsp_", "") + ".sm"))
            model, _ = rcpsp_model(inst, int(v.max()))
        else:
            inst = FG.read_jsp(os.path.join(LOC, "jsp_sel", t.task_id.replace("jsp_", "") + ".json"))
            model, _ = jsp_model(inst)
        rec = dict(task_id=t.task_id, family=t.family, opt=t.opt, H=H, lb=t.lb, lb_strong=t.lb_strong)
        for lim in LIMITS:
            lb, ub, st, sec = solve(model, None, lim)
            rec.update({f"cp{int(lim)}_lb": lb, f"cp{int(lim)}_ub": ub, f"cp{int(lim)}_status": st, f"cp{int(lim)}_sec": round(sec, 2)})
        out.append(rec); print(t.task_id, rec["opt"], rec["cp1_lb"], rec["cp10_lb"], rec["cp10_status"], flush=True)
    d = pd.DataFrame(out); d.to_csv(os.path.join(DATA, "index_factory_cpsat.csv"), index=False)
    for lim in LIMITS:
        c = f"cp{int(lim)}"
        d[c + "_gamma"] = np.where(d.H > 0, (d.opt - d[c + "_lb"]) / d.H, np.nan)
        d[c + "_rel"] = (d.opt - d[c + "_lb"]) / d.opt
    d["g_strong"] = np.where(d.H > 0, (d.opt - d.lb_strong) / d.H, np.nan)
    agg = {}
    for fam, g in d.groupby("family"):
        gh = g[g.H > 0]
        agg[fam] = {"n": len(g), "n_H>0": len(gh), "g_strong_med": gh.g_strong.median()}
        for lim in LIMITS:
            c = f"cp{int(lim)}"
            agg[fam].update({c + "_gamma_med": gh[c + "_gamma"].median(), c + "_rel_med": g[c + "_rel"].median(),
                             c + "_exact": float(np.mean(g[c + "_lb"] >= g.opt)), c + "_optimal": float(np.mean(g[c + "_status"] == "OPTIMAL"))})
    print(pd.DataFrame(agg).round(3).to_string())
    d.to_csv(os.path.join(HERE, "results_w5", "cpsat.csv"), index=False)


if __name__ == "__main__":
    main()
