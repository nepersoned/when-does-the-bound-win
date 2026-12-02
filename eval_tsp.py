"""TSP analysis.
1. Synthetic bound sweep with the fixed estimators E1-E9, same protocol as eval_sweep (k = 5, 10, 20; 100 draws without
   replacement) -> results_sweep/tsp.csv (bed 'tsp', each instance its own group).
2. Real bounds (1-tree, Held-Karp): gamma_real, errors at k = 10, calibrated blend transferred from small (n <= 150) to
   large instances and chosen on 20% splits, paired bootstrap intervals; errors in units of H and in % of L.
  python -I eval_tsp.py
"""
import os, json, zlib, math, importlib.util
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
V1 = _load("floor_v1"); V2 = _load("floor_v2"); LP = _load("eval_lp"); SW = _load("eval_sweep"); W6 = _load("eval_w6")
import numpy as np, pandas as pd, torch

R = [json.loads(l) for l in open("./data/tsp_runs.jsonl")]
print("instances", len(R))


def sweep():
    path = os.path.join(HERE, "results_sweep", "tsp.csv")
    if os.path.exists(path): return pd.read_csv(path)
    gbm, qr, c = LP.train_baselines()
    m1 = V1.FloorNet(); m1.load_state_dict(torch.load(os.path.join(HERE, "model_v1b.pt"))); m1.eval()
    m2 = V2.FloorNetLB(); m2.load_state_dict(torch.load(os.path.join(HERE, "model_v2.pt"))); m2.eval()
    rows = []
    for r in R:
        v = np.array(r["values"], float); L = float(r["opt"]); H = float(np.median(v) - L); tid = "tsp_" + r["instance"]
        if H <= 0: continue
        rr = np.random.default_rng(zlib.crc32(tid.encode()))
        for k in SW.KS:
            y = v[np.argsort(rr.random((SW.REPS, len(v))), 1)[:, :k]]; reach = float(np.mean(y.min(1) <= L + 1e-9))
            for g in SW.GAMMAS:
                LB = np.full(SW.REPS, np.nan) if g is None else np.full(SW.REPS, L - g * H)
                est = SW.estimates(y, LB, (gbm, qr, c, m1, m2))
                rec = dict(dataset="tsp", task_id=tid, group=tid, k=k, gamma=-1.0 if g is None else g, H=H, L=L, reach=reach,
                           g_weak=(L - r["lb_weak"]) / H, g_strong=(L - r["lb_hk"]) / H)
                for e, Lh in est.items(): rec[e] = float(np.median(np.abs(Lh - L) / H))
                rows.append(rec)
    d = pd.DataFrame(rows); d.to_csv(path, index=False); return d


def q(k, b): return (2 * (1 - 2 ** (-1 / k))) ** (1 / b)


def main():
    d = sweep(); I = pd.DataFrame([dict(inst=r["instance"], n=r["n"], L=r["opt"], H=np.median(r["values"]) - r["opt"],
                                         hit=np.mean(np.array(r["values"]) <= r["opt"]), gap_med=(np.median(r["values"]) - r["opt"]) / r["opt"] * 100,
                                         rel_weak=(r["opt"] - r["lb_weak"]) / r["opt"] * 100, rel_hk=(r["opt"] - r["lb_hk"]) / r["opt"] * 100,
                                         hk_exact=r["lb_hk"] >= r["opt"], sec=r["sec_runs"] / 50) for r in R])
    print(I.describe().round(3).to_string())
    print("H>0 tasks:", int((I.H > 0).sum()), " median run gap %:", round(I.gap_med.median(), 2), " HK exact:", int(I.hk_exact.sum()))
    nb = d[d.gamma == -1]
    g = nb.groupby("k").E1_min.median(); b5 = math.log(2 * (1 - 2 ** (-1 / 5))) / math.log(g[5])
    print("\ngamma*_min:", g.round(3).to_dict(), " beta5", round(b5, 2), " forecast k10", round(q(10, b5), 3), " k20", round(q(20, b5), 3))
    t = d[(d.k == 10) & (d.gamma >= 0)].groupby("gamma")[["E1_min", "E2_lb", "E5_ratio", "E8_v1b", "E9_v2", "E7_gbm"]].median()
    print("\nk=10 sweep:"); print(t.round(3).to_string())
    env = d[(d.k == 10) & (d.gamma >= 0)].groupby("gamma")[["E4_maxlb_spacing", "E5_ratio", "E6_qr", "E7_gbm", "E9_v2"]].median().min(1)
    cr = [gm for gm in env.index if t.loc[gm, "E2_lb"] > env.loc[gm]]
    print("envelope crossover (first grid gamma):", min(cr) if cr else None)
    print("no-bound k=10:", nb[nb.k == 10][["E1_min", "E3_spacing", "E6_qr", "E7_gbm", "E8_v1b"]].median().round(3).to_dict())
    one = d[(d.k == 10) & (d.gamma == -1)]
    print("gamma_real median weak / HK:", round(one.g_weak.median(), 3), round(one.g_strong.median(), 3),
          " share HK < 0.42 gamma*_min:", round(float(np.mean(one.g_strong < 0.42 * one.E1_min)), 2), " share HK < gamma*_min:", round(float(np.mean(one.g_strong < one.E1_min)), 2))

    # real bounds, calibrated blend
    per = {"small": {}, "large": {}}
    for r in R:
        v = np.array(r["values"], float); e = W6.task_errors(v, "tsp_" + r["instance"], float(r["opt"]), {"weak": r["lb_weak"], "strong": r["lb_hk"]})
        if e: per["small" if r["n"] <= 150 else "large"][r["instance"]] = (e, float(np.median(v) - r["opt"]) / r["opt"] * 100)
    print("\nsmall/large tasks with H>0:", len(per["small"]), len(per["large"]))
    out = []
    for b in ("weak", "strong"):
        sm = [x[0][b] for x in per["small"].values()]; lg = [x[0][b] for x in per["large"].values()]
        r1, cols = W6.evaluate(sm, lg, "P1")
        row = dict(bound=b, gamma_med=round(float(np.median([x["gamma"] for x in lg])), 3), c_transfer=r1["c_cal"])
        for k_ in ("bound only", "min", "E5", "E8", "calibrated c"):
            row[k_] = round(float(np.median(cols[k_])), 3)
        for k_ in ("E8", "calibrated c"):
            gain = np.array(cols["bound only"]) - np.array(cols[k_]); lo, hi = W6.boot_ci(gain)
            row[f"gain {k_} (paired)"] = f"{np.median(gain):+.3f} [{lo:+.3f},{hi:+.3f}] mean {gain.mean():+.3f}"
        allt = sm + lg; reps = []
        rng = np.random.default_rng(3)
        for _ in range(200):
            p = rng.permutation(len(allt)); nc = max(1, round(0.2 * len(allt)))
            reps.append(W6.evaluate([allt[i] for i in p[:nc]], [allt[i] for i in p[nc:]], "P2")[0])
        R2 = pd.DataFrame(reps); row["20% c"] = round(R2.c_cal.median(), 3); row["20% blend"] = round(R2["calibrated c"].median(), 3); row["20% bound"] = round(R2["bound only"].median(), 3)
        out.append(row)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    O = pd.DataFrame(out); print("\nreal bounds, k=10, errors / H (large instances, transfer from small)"); print(O.to_string(index=False))
    O.to_csv(os.path.join(HERE, "results_w8", "tsp_real.csv"), index=False)
    print("median H in % of L (large):", round(float(np.median([x[1] for x in per["large"].values()])), 2))


if __name__ == "__main__":
    main()
