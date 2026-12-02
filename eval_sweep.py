"""X1 bound-strength sweep. Fixed estimator set E1..E9, artificial bound LB = L - gamma * H.
  python -I eval_sweep.py run [tables|coco|factory|weise ...]
  python -I eval_sweep.py report
Per-dataset results go to results_sweep/<name>.csv (rerun skips finished datasets).
"""
import os, sys, math, zlib, time, importlib.util
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
V1 = _load("floor_v1"); V2 = _load("floor_v2"); LP = _load("eval_lp")
import numpy as np, pandas as pd, torch

DATA = V1.DATA; OUT = os.path.join(HERE, "results_sweep"); os.makedirs(OUT, exist_ok=True)
GAMMAS = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, None]          # None = no bound
KS, REPS = (5, 10, 20), 100
EST = ["E1_min", "E2_lb", "E3_spacing", "E4_maxlb_spacing", "E5_ratio", "E6_qr", "E7_gbm", "E8_v1b", "E9_v2"]


def datasets():
    idx = pd.read_csv(os.path.join(DATA, "index.csv"))
    yield "tables", [(t.task_id, str(t.cluster), os.path.join(DATA, "tasks", t.task_id + ".npy"), None, None, None)
                     for t in idx.itertuples()], True
    ic = pd.read_csv(os.path.join(DATA, "index_coco_new.csv"))
    ic = ic[ic.hit_frac < 1].sample(n=2000, random_state=2026)
    yield "coco", [(t.task_id, f"f{t.func}", os.path.join(DATA, "coco_new_tasks", t.task_id + ".npy"), 0.0, None, None)
                   for t in ic.itertuples()], False
    fx = pd.read_csv(os.path.join(DATA, "index_factory_lp.csv"))
    yield "factory", [(t.task_id, t.family, os.path.join(DATA, "factory_tasks", t.task_id + ".npy"), float(t.opt),
                       float(t.lb), float(t.lb_strong)) for t in fx.itertuples()], False
    wp = os.path.join(DATA, "index_weise.csv")
    if os.path.exists(wp):
        w = pd.read_csv(wp); w = w[w.opt.notna()]
        yield "weise", [(t.task_id, t.inst, os.path.join(DATA, "weise_tasks", t.task_id + ".npy"), float(t.opt),
                         float(t.lb), float(t.lb_strong)) for t in w.itertuples()], False


def estimates(y, LB, models):
    """y (R,k); LB (R,) with nan = no bound. Returns dict name -> (R,) estimates."""
    gbm, qr, c, m1, m2 = models
    m = y.min(1); ys = np.sort(y, 1); sp = 2 * ys[:, 0] - ys[:, 1]
    has = np.isfinite(LB); lb = np.where(has, LB, -np.inf)
    out = {"E1_min": m, "E2_lb": np.where(has, LB, m), "E3_spacing": sp, "E4_maxlb_spacing": np.maximum(lb, sp),
           "E5_ratio": np.where(has, lb + c * (m - np.where(has, LB, 0)), sp)}
    for name, mdl in (("E6_qr", qr), ("E7_gbm", gbm)):   # LP.from_t clips with LB; nan LB would poison the result
        F, mm, ss = LP.feats(y, LB)
        out[name] = mm - ss * np.maximum(np.exp(mdl.predict(F)) - V1.EPS, 0)
    out["E8_v1b"] = V1.nn_floor(m1, y)[:, 1]
    out["E9_v2"] = V2.predict(m2, y, LB)[:, 1] if has.any() else out["E8_v1b"]
    for kk in out:                                    # every estimate lies in [LB, m]
        out[kk] = np.minimum(np.maximum(out[kk], lb), m)
    return out


def run(names):
    gbm, qr, c = LP.train_baselines()
    m1 = V1.FloorNet(); m1.load_state_dict(torch.load(os.path.join(HERE, "model_v1b.pt"))); m1.eval()
    m2 = V2.FloorNetLB(); m2.load_state_dict(torch.load(os.path.join(HERE, "model_v2.pt"))); m2.eval()
    models = (gbm, qr, c, m1, m2)
    for name, tasks, replace in datasets():
        if names and name not in names:
            continue
        path = os.path.join(OUT, name + ".csv")
        if os.path.exists(path):
            print(name, "done already"); continue
        t0 = time.time(); rows = []
        for i, (tid, grp, f, L, lbw, lbs) in enumerate(tasks):
            v = np.load(f, allow_pickle=False).astype(float); v = v[np.isfinite(v)]
            Lt = float(v.min()) if L is None else L
            H = float(np.median(v) - Lt)
            if H <= 0 or len(v) < 6:
                continue
            r = np.random.default_rng(zlib.crc32(tid.encode()))
            for k in KS:
                if not replace and k >= len(v):   # need more runs than attempts
                    continue
                y = v[r.integers(0, len(v), (REPS, k))] if replace else v[np.argsort(r.random((REPS, len(v))), 1)[:, :k]]
                reach = float(np.mean(y.min(1) <= Lt + 1e-9))
                for g in GAMMAS:
                    LB = np.full(REPS, np.nan) if g is None else np.full(REPS, Lt - g * H)
                    est = estimates(y, LB, models)
                    rec = dict(dataset=name, task_id=tid, group=grp, k=k, gamma=-1.0 if g is None else g, H=H, L=Lt, reach=reach,
                               g_weak=np.nan if lbw is None else (Lt - lbw) / H, g_strong=np.nan if lbs is None else (Lt - lbs) / H)
                    for e, Lh in est.items():
                        rec[e] = float(np.median(np.abs(Lh - Lt) / H))
                    rows.append(rec)
            if i % 200 == 0:
                print(name, i, "/", len(tasks), round(time.time() - t0), "s", flush=True)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(name, "saved", len(rows), "rows", round(time.time() - t0), "s", flush=True)


def report():
    d = pd.concat([pd.read_csv(os.path.join(OUT, f)) for f in sorted(os.listdir(OUT)) if f.endswith(".csv")])
    d["fam"] = np.where(d.dataset == "factory", d.group, d.dataset)
    for (fam, k), g in d[d.k == 10].groupby(["fam", "k"]):
        t = g.groupby(["gamma", "group"])[EST].median().groupby("gamma").median()   # task -> group -> overall
        print(f"\n== {fam} k={k} (median of group medians, error / H)")
        print(t.round(3).to_string())
        stat = t[["E5_ratio", "E9_v2", "E6_qr", "E7_gbm", "E4_maxlb_spacing"]].min(1)
        cross = [gm for gm in t.index if gm >= 0 and t.loc[gm, "E2_lb"] > stat.loc[gm]]
        print("first gamma where some fixed statistical estimator beats bound-only:", min(cross) if cross else "none")
        for col in ("g_weak", "g_strong"):
            if g[col].notna().any():
                print(col, "median real gamma", round(g.drop_duplicates("task_id")[col].median(), 3))


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2:]), "report": report}[sys.argv[1]]()
