"""W6 (post-hoc, third review round): does the map change decisions on instances a solver does not close quickly?
Hard set: 32 closed Taillard/DMU job shops (15x15 .. 30x20), 100 runs each of the same ILS as the JSP test bed.
Bounds: machine/job load (weak), preemptive one-machine (strong), CP-SAT after 1 s and 10 s (8 workers).
Held-out evaluation of a CALIBRATED blend LB + c (m - LB), c chosen on solved instances:
  P1 transfer: c chosen on the 51 small JSP tasks (same bound type), applied to the hard set;
  P2 within-class: c chosen on a random 20% of the hard instances, error on the other 80% (200 splits).
Also P2 on the existing classes (JSP, RCPSP; Weise leave-one-instance-out) for the selection table.
Reported: median error / H at k=10, with 95% instance-bootstrap intervals.
  FLOOR_DATA=./data/processed python -I eval_w6.py
"""
import os, json, zlib, importlib.util
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
V1 = _load("floor_v1"); FG = _load("factory_gen"); BL = _load("bounds_lp"); CP = _load("bounds_cpsat"); SW = _load("eval_sweep")
import numpy as np, pandas as pd, torch

LOC = "./data"; DATA = os.environ.get("FLOOR_DATA", LOC + "/processed")
OUT = os.path.join(HERE, "results_w6"); os.makedirs(OUT, exist_ok=True)
K, REPS, C588 = 10, 200, 0.588
CS = np.round(np.linspace(0, 1, 101), 3)
m1 = V1.FloorNet(); m1.load_state_dict(torch.load(os.path.join(HERE, "model_v1b.pt"))); m1.eval()
rng = np.random.default_rng(2027)


def hard_index():
    p = os.path.join(OUT, "hard_index.csv")
    if os.path.exists(p):
        return pd.read_csv(p)
    opt = json.load(open(LOC + "/jsp_hard_optima.json")); rows = []
    for line in open(LOC + "/factory_runs/out_jsp_hard.jsonl"):
        r = json.loads(line); name = r["instance"]
        inst = FG.read_jsp(f"{LOC}/jsp_hard/{name}.json"); v = np.array(r["values"], float)
        np.save(os.path.join(OUT, f"hard_{name}.npy"), v, allow_pickle=False)
        rec = dict(task_id="hard_" + name, inst=name, size=f"{len(inst['jobs'])}x{inst['M']}", opt=opt[name], n=len(v),
                   min_run=v.min(), med_run=float(np.median(v)), lb=r["lb"], lb_strong=BL.one_machine(inst))
        model, _ = CP.jsp_model(inst)
        for lim in (1.0, 10.0):
            lb, ub, st, sec = CP.solve(model, None, lim)
            rec.update({f"cp{int(lim)}_lb": lb, f"cp{int(lim)}_ub": ub, f"cp{int(lim)}_status": st})
        assert rec["lb"] <= rec["opt"] and rec["lb_strong"] <= rec["opt"] and rec["cp10_lb"] <= rec["opt"] <= v.min(), rec
        rows.append(rec); print(name, rec["opt"], rec["min_run"], rec["lb_strong"], rec["cp10_lb"], rec["cp10_ub"], rec["cp10_status"], flush=True)
    d = pd.DataFrame(rows); d.to_csv(p, index=False); return d


def draws(v, tid):
    r = np.random.default_rng(zlib.crc32(tid.encode()) + 31)
    return v[np.argsort(r.random((REPS, len(v))), 1)[:, :K]]


def task_errors(v, tid, L, bounds):
    """per bound: errors of E2, E5, E8, min and the blend for every c on the grid (median over draws)."""
    H = float(np.median(v) - L)
    if H <= 0:
        return None
    y = draws(v, tid); m = y.min(1); free = np.minimum(V1.nn_floor(m1, y)[:, 1], m)
    out = {}
    for bname, LB in bounds.items():
        e = lambda x: float(np.median(np.abs(np.minimum(np.maximum(x, LB), m) - L) / H))
        out[bname] = dict(gamma=(L - LB) / H, E1=e(m), E2=e(np.full(REPS, LB)), E5=e(LB + C588 * (m - LB)), E8=e(free),
                          blend=np.array([e(LB + c * (m - LB)) for c in CS]))
    return out


def boot_ci(x):
    x = np.asarray(x); i = rng.integers(0, len(x), (1000, len(x)))
    return np.percentile(np.median(x[i], 1), [2.5, 97.5])


def evaluate(cal, test, label):
    """cal, test: lists of per-task dicts for one bound. c and the pick are chosen on cal (median error)."""
    c_idx = int(np.argmin(np.median(np.stack([t["blend"] for t in cal]), 0)))
    pick = min(("E2", "E5", "E8"), key=lambda k_: np.median([t[k_] for t in cal]))
    res = {"c_cal": float(CS[c_idx]), "pick": pick}
    cols = {"bound only": [t["E2"] for t in test], "min": [t["E1"] for t in test], "E5": [t["E5"] for t in test],
            "E8": [t["E8"] for t in test], "calibrated c": [t["blend"][c_idx] for t in test],
            "calibrated pick": [t[pick] for t in test], "oracle c per task": [t["blend"].min() for t in test]}
    for k_, x in cols.items():
        res[k_] = float(np.median(x))
    return res, cols


def main():
    hi = hard_index()
    small = pd.read_csv(os.path.join(DATA, "index_factory_lp.csv")).query("family == 'jsp'")
    cps = pd.read_csv(os.path.join(HERE, "results_w5", "cpsat.csv")).set_index("task_id")
    print("\nhard set:", len(hi), "instances; sizes", hi["size"].value_counts().to_dict())
    print("CP-SAT optimal within 1 s / 10 s:", int((hi.cp1_status == "OPTIMAL").sum()), int((hi.cp10_status == "OPTIMAL").sum()),
          "| CP-SAT 10 s incumbent better than the best of 100 runs on", int((hi.cp10_ub < hi.min_run).sum()))
    H = {}; per = {"hard": {}, "small": {}}
    for t in hi.itertuples():
        v = np.load(os.path.join(OUT, f"hard_{t.inst}.npy"))
        e = task_errors(v, t.task_id, t.opt, {"weak": t.lb, "strong": t.lb_strong, "cpsat10": t.cp10_lb})
        if e: per["hard"][t.task_id] = e
    for t in small.itertuples():
        v = np.load(os.path.join(DATA, "factory_tasks", t.task_id + ".npy")).astype(float)
        e = task_errors(v, t.task_id, t.opt, {"weak": t.lb, "strong": t.lb_strong, "cpsat10": cps.loc[t.task_id, "cp10_lb"]})
        if e: per["small"][t.task_id] = e
    print("tasks with H>0: hard", len(per["hard"]), "small", len(per["small"]))
    g = pd.DataFrame([dict(task=k, bound=b, gamma=x["gamma"], gmin=x["E1"]) for k, e in per["hard"].items() for b, x in e.items()])
    print("\nhard set: median gamma_real by bound, and share below the E5 switch 0.42 gamma*_min / below gamma*_min (per task)")
    for b, gg in g.groupby("bound"):
        print(b, round(gg.gamma.median(), 3), "| exact", round(float(np.mean(gg.gamma <= 0)), 2), "| <0.42 gmin", round(float(np.mean(gg.gamma < 0.42 * gg.gmin)), 2),
              "| <gmin", round(float(np.mean(gg.gamma < gg.gmin)), 2), "| median gamma*_min", round(gg.gmin.median(), 3))
    summ = []
    for b in ("weak", "strong", "cpsat10"):
        hard = [e[b] for e in per["hard"].values()]; sm = [e[b] for e in per["small"].values()]
        r1, cols = evaluate(sm, hard, "P1")
        row = dict(protocol="P1 small->hard", bound=b, **{k_: (round(v_, 3) if isinstance(v_, float) else v_) for k_, v_ in r1.items()})
        for k_ in ("bound only", "min", "E8", "calibrated c"):
            lo, hi_ = boot_ci(cols[k_]); row[k_ + " CI"] = f"[{lo:.3f},{hi_:.3f}]"
        diff = np.array(cols["calibrated c"]) - np.array(cols["bound only"]); lo, hi_ = boot_ci(diff)
        row["calc - bound"] = f"{np.median(diff):+.3f} [{lo:+.3f},{hi_:+.3f}]"
        diff = np.array(cols["calibrated c"]) - np.array(cols["E8"]); lo, hi_ = boot_ci(diff)
        row["calc - E8"] = f"{np.median(diff):+.3f} [{lo:+.3f},{hi_:+.3f}]"
        summ.append(row)
        reps = []
        for _ in range(200):
            idx = rng.permutation(len(hard)); nc = max(1, int(round(0.2 * len(hard))))
            reps.append(evaluate([hard[i] for i in idx[:nc]], [hard[i] for i in idx[nc:]], "P2")[0])
        R = pd.DataFrame(reps)
        summ.append(dict(protocol="P2 20% hard", bound=b, c_cal=round(R.c_cal.median(), 3), pick=R.pick.mode()[0],
                         **{k_: round(R[k_].median(), 3) for k_ in ("bound only", "min", "E5", "E8", "calibrated c", "calibrated pick", "oracle c per task")}))
    S = pd.DataFrame(summ); S.to_csv(os.path.join(OUT, "calibrated_hard.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\nheld-out errors at k=10 (median over instances; P2 median over 200 splits)"); print(S.to_string(index=False))

    # P2 on existing classes, for the selection table
    rows = []
    for name, tasks, replace in SW.datasets():
        if name not in ("factory", "weise"): continue
        for tid, grp, f, L, lbw, lbs in tasks:
            v = np.load(f).astype(float)
            e = task_errors(v, tid, L, {"weak": lbw, "strong": lbs})
            if e: rows.append((grp if name == "factory" else "weise", grp if name == "weise" else tid, e))
    out = []
    for cls in ("jsp", "rcpsp", "weise"):
        items = [(i, e) for c_, i, e in rows if c_ == cls]; insts = sorted(set(i for i, _ in items))
        for b in ("weak", "strong"):
            if cls == "weise":
                splits = [[x for x in insts if x != h] for h in insts]   # leave one instance out: calibrate on 3
            else:
                splits = [list(rng.choice(insts, max(1, int(round(0.2 * len(insts)))), replace=False)) for _ in range(200)]
            R = []
            for cal in splits:
                ca = [e[b] for i, e in items if i in cal]; te = [e[b] for i, e in items if i not in cal]
                R.append(evaluate(ca, te, "cls")[0])
            R = pd.DataFrame(R)
            out.append(dict(cls=cls, bound=b, c_cal_median=R.c_cal.median(), **{k_: round(R[k_].median(), 3) for k_ in ("bound only", "E5", "E8", "calibrated c", "calibrated pick", "oracle c per task")}))
    O = pd.DataFrame(out); O.to_csv(os.path.join(OUT, "calibrated_classes.csv"), index=False)
    print("\ncalibrated c on the existing classes (20% splits; Weise leave-one-instance-out)"); print(O.to_string(index=False))


if __name__ == "__main__":
    main()
