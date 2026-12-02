"""W5 (post-hoc, after the second round of external reviews of the W1 revision).
A. One-point extrapolation: beta from k=5 only (per test bed), predict k=10, 20; per-k inverted beta; group vs task
   aggregation; Weise per instance.
B. Regret at k=10 against GLOBAL fixed estimators (same estimator on every test bed): min, E5, E8, plus per-bed best.
C. Dense gamma grid (k=10) for E1, E2, E5, E8 and the optimal constant c*(gamma) of LB + c (m - LB).
D. Integer resolution: errors of the minimum in objective units (RCPSP, JSP), 1/H distribution.
E. Class-rule baseline LB * (1 + class median relative gap) next to E2/E5/E8, 20% calibration splits,
   and leave-one-instance-out for Weise.
  FLOOR_DATA=./data/processed python -I eval_w5.py
"""
import os, math, zlib, importlib.util
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
V1 = _load("floor_v1"); SW = _load("eval_sweep")
import numpy as np, pandas as pd, torch
from scipy.optimize import brentq

OUT = os.path.join(HERE, "results_w5"); os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 220)
C = 0.588


def q(k, b):
    return (2 * (1 - 2 ** (-1 / k))) ** (1 / b)


def inv_beta(k, e):
    # q_k(beta) = e  ->  beta = ln(2(1-2^-1/k)) / ln(e)
    return math.log(2 * (1 - 2 ** (-1 / k))) / math.log(e)


def part_a():
    d = pd.concat([pd.read_csv(os.path.join(HERE, "results_sweep", f)) for f in os.listdir(os.path.join(HERE, "results_sweep")) if f.endswith(".csv")])
    d["bed"] = np.where(d.dataset == "factory", d.group, d.dataset)
    nb = d[d.gamma == -1]
    grp = nb.groupby(["bed", "k", "group"]).E1_min.median().groupby(["bed", "k"]).median()
    tsk = nb.groupby(["bed", "k"]).E1_min.median()
    rows = []
    for bed in ["coco", "tables", "rcpsp", "jsp", "weise"]:
        o = grp.loc[bed]; b5 = inv_beta(5, o[5])
        r = dict(bed=bed, beta_from_k5=round(b5, 2))
        for k in (5, 10, 20):
            if k in o.index:
                r[f"obs{k}"] = round(o[k], 3); r[f"task{k}"] = round(tsk.loc[(bed, k)], 3)
                r[f"beta_inv{k}"] = round(inv_beta(k, o[k]), 2)
                if k > 5: r[f"pred{k}"] = round(q(k, b5), 3)
        rows.append(r)
    t = pd.DataFrame(rows); print("A1. one-point extrapolation from k=5 (group-level medians; task-level in task*)"); print(t.to_string(index=False))
    t.to_csv(os.path.join(OUT, "extrap.csv"), index=False)
    w = nb[nb.dataset == "weise"].groupby(["group", "k"]).E1_min.median().unstack()
    w["beta_inv5"] = [inv_beta(5, x) for x in w[5]]; w["beta_inv10"] = [inv_beta(10, x) for x in w[10]]
    gs = d[(d.dataset == "weise")].drop_duplicates("task_id").groupby("group")[["g_weak", "g_strong"]].median()
    print("\nA2. Weise per instance: median error of the min by k, inverted beta, real gamma"); print(w.join(gs).round(3).to_string())
    # regret vs global fixed estimators (part B) uses the same frame
    print("\nB. bound-only minus estimator, k=10 (negative = bound better)")
    EST = ["E1_min", "E3_spacing", "E5_ratio", "E6_qr", "E7_gbm", "E8_v1b", "E9_v2"]
    k10 = d[(d.k == 10) & (d.gamma >= 0)]; out = []
    for bed, g in k10.groupby("bed"):
        tt = g.groupby(["gamma", "group"])[["E2_lb", "E4_maxlb_spacing"] + EST].median().groupby("gamma").median()
        best = tt[EST].mean().idxmin()
        for name, col in (("min", "E1_min"), ("E5 (global)", "E5_ratio"), ("E8 (global)", "E8_v1b"), (f"best/bed {best}", best)):
            out.append(dict(bed=bed, vs=name, **{f"g{gm}": round(tt.loc[gm, "E2_lb"] - tt.loc[gm, col], 3) for gm in tt.index}))
        env = tt[["E4_maxlb_spacing", "E5_ratio", "E6_qr", "E7_gbm", "E9_v2"]].min(1)
        out.append(dict(bed=bed, vs="envelope", **{f"g{gm}": round(tt.loc[gm, "E2_lb"] - env.loc[gm], 3) for gm in tt.index}))
    b = pd.DataFrame(out); print(b.to_string(index=False)); b.to_csv(os.path.join(OUT, "regret_global.csv"), index=False)


GD = [0.0, 0.01, 0.03, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0]
CS = np.round(np.sort(np.append(np.linspace(0, 1, 41), 0.588)), 3)


def draws(name, tasks, replace, k=10, reps=100, seed_add=11):
    for tid, grp, f, L, lbw, lbs in tasks:
        v = np.load(f, allow_pickle=False).astype(float); v = v[np.isfinite(v)]
        Lt = float(v.min()) if L is None else L; H = float(np.median(v) - Lt)
        if H <= 0 or len(v) < 6 or (not replace and k >= len(v)):
            continue
        r = np.random.default_rng(zlib.crc32(tid.encode()) + seed_add)
        y = v[r.integers(0, len(v), (reps, k))] if replace else v[np.argsort(r.random((reps, len(v))), 1)[:, :k]]
        yield tid, grp, Lt, H, lbw, lbs, y


def part_c():
    m1 = V1.FloorNet(); m1.load_state_dict(torch.load(os.path.join(HERE, "model_v1b.pt"))); m1.eval()
    rows = []
    for name, tasks, replace in SW.datasets():
        for tid, grp, Lt, H, lbw, lbs, y in draws(name, tasks, replace):
            bed = grp if name == "factory" else name
            m = y.min(1); free = np.minimum(V1.nn_floor(m1, y)[:, 1], m)
            for g in GD:
                LB = Lt - g * H
                rec = dict(bed=bed, group=grp, task_id=tid, gamma=g, E1=float(np.median((m - Lt) / H)), E2=g,
                           E8=float(np.median(np.abs(np.maximum(free, LB) - Lt) / H)))
                for c in CS:
                    rec[f"c{c}"] = float(np.median(np.abs(LB + c * (m - LB) - Lt) / H))
                rows.append(rec)
        print(name, "C done", flush=True)
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "dense.csv"), index=False)
    cc = [f"c{c}" for c in CS]
    t = d.groupby(["bed", "gamma", "group"])[["E1", "E2", "E8"] + cc].median().groupby(["bed", "gamma"]).median()
    t["c_star"] = [float(x[1:]) for x in t[cc].idxmin(1)]; t["err_c_star"] = t[cc].min(1)
    print("\nC. dense gamma grid, k=10 (E5 = c 0.588)")
    t["E5"] = t["c0.588"]
    print(t[["E1", "E2", "E5", "E8", "c_star", "err_c_star"]].round(3).to_string())
    t[["E1", "E2", "E5", "E8", "c_star", "err_c_star"]].to_csv(os.path.join(OUT, "dense_summary.csv"))


def part_d():
    fx = pd.read_csv(os.path.join(SW.DATA, "index_factory_lp.csv")); rows = []
    for t in fx.itertuples():
        v = np.load(os.path.join(SW.DATA, "factory_tasks", t.task_id + ".npy")).astype(float)
        H = float(np.median(v) - t.opt)
        if H <= 0: continue
        r = np.random.default_rng(zlib.crc32(t.task_id.encode()) + 12)
        y = v[np.argsort(r.random((200, len(v))), 1)[:, :10]]; gap = y.min(1) - t.opt
        rows.append(dict(family=t.family, task_id=t.task_id, H=H, inv_H=1 / H, exact=np.mean(gap == 0), one=np.mean(gap == 1),
                         two_plus=np.mean(gap >= 2), med_gap_units=np.median(gap), med_gap_H=np.median(gap) / H,
                         lbw_units=t.opt - t.lb, lbs_units=t.opt - t.lb_strong))
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "units.csv"), index=False)
    print("\nD. minimum of k=10 runs in objective units (tasks with H>0)")
    print(d.groupby("family")[["H", "inv_H", "exact", "one", "two_plus", "med_gap_units", "med_gap_H", "lbw_units", "lbs_units"]].median().round(3).to_string())
    print("share of tasks with H<=3:", d.groupby("family").H.apply(lambda s: round(float(np.mean(s <= 3)), 3)).to_dict())
    print("1/H quantiles rcpsp:", d[d.family == "rcpsp"].inv_H.quantile([.1, .25, .5, .75, .9]).round(3).to_dict())


def part_e():
    m1 = V1.FloorNet(); m1.load_state_dict(torch.load(os.path.join(HERE, "model_v1b.pt"))); m1.eval()
    rows = []
    for name, tasks, replace in SW.datasets():
        if name not in ("factory", "weise"): continue
        for tid, grp, Lt, H, lbw, lbs, y in draws(name, tasks, replace, seed_add=5):
            m = y.min(1); free = np.minimum(V1.nn_floor(m1, y)[:, 1], m)
            for bname, LB in (("weak", lbw), ("strong", lbs)):
                rows.append(dict(cls=grp if name == "factory" else "weise", inst=grp if name == "weise" else tid, task_id=tid,
                                 bound=bname, L=Lt, H=H, LB=LB, relgap=(Lt - LB) / LB, m=m, free=np.maximum(free, LB)))
        print(name, "E draws done", flush=True)
    rng = np.random.default_rng(2026); res = []
    err = lambda x, r: float(np.median(np.abs(np.minimum(np.maximum(x, r["LB"]), r["m"]) - r["L"]) / r["H"]))
    for (cls, bname), g in pd.DataFrame(rows).groupby(["cls", "bound"]):
        g = g.reset_index(drop=True); insts = g.inst.unique()
        E = {}
        recs = [x._asdict() for x in g.itertuples()]
        E["E2"] = np.array([float(np.median(np.abs(r["LB"] - r["L"]) / r["H"])) for r in recs])
        E["E5"] = np.array([err(r["LB"] + C * (r["m"] - r["LB"]), r) for r in recs])
        E["E8"] = np.array([err(r["free"], r) for r in recs])
        splits = []
        if cls == "weise":
            splits = [("LOIO " + i, insts[insts != i]) for i in insts]
        for s in range(200):
            splits.append(("rand", rng.choice(insts, max(1, int(round(0.2 * len(insts)))), replace=False)))
        out = {"E2": [], "E5": [], "E8": [], "classgap": [], "classpick": [], "best_fixed": []}
        loio = []
        for lab, cal in splits:
            ci = g.inst.isin(cal).values; te = ~ci
            gmed = float(np.median(g.relgap[ci]))
            cg = np.array([err(r["LB"] * (1 + gmed), r) for r, c_ in zip(recs, ci) if not c_])
            pick = min(("E2", "E5", "E8"), key=lambda e: np.median(E[e][ci]))
            vals = {"E2": np.median(E["E2"][te]), "E5": np.median(E["E5"][te]), "E8": np.median(E["E8"][te]),
                    "classgap": np.median(cg), "classpick": np.median(E[pick][te])}
            vals["best_fixed"] = min(vals["E2"], vals["E5"], vals["E8"])
            if lab == "rand":
                for k_, v_ in vals.items(): out[k_].append(v_)
            else:
                loio.append(dict(held_out=lab[5:], gmed_cal=round(gmed, 4), pick=pick, **{k_: round(float(v_), 3) for k_, v_ in vals.items()}))
        res.append(dict(cls=cls, bound=bname, **{k_: round(float(np.median(v_)), 3) for k_, v_ in out.items()},
                        relgap_median=round(float(g.drop_duplicates("inst").relgap.median()), 4)))
        if loio:
            print(f"\nE2. Weise leave-one-instance-out, {bname} bound"); print(pd.DataFrame(loio).to_string(index=False))
    r = pd.DataFrame(res); print("\nE1. class rules, 20% calibration (median over 200 splits)"); print(r.to_string(index=False))
    r.to_csv(os.path.join(OUT, "classgap.csv"), index=False)


if __name__ == "__main__":
    import sys
    parts = sys.argv[1] if len(sys.argv) > 1 else "adec"
    for ch in parts:
        {"a": part_a, "d": part_d, "e": part_e, "c": part_c}[ch]()
