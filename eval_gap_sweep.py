"""GAP in the map (added after the v11 reviews; same protocol as eval_tsp.py part 1, not registered).
Synthetic bound sweep with E1-E9 on all 45 GAP instances (k = 5, 10, 20; 100 draws without replacement)
-> results_sweep/gap.csv (bed 'gap', each instance its own group; g_weak = LP bound, g_strong = HiGHS 10-s bound).
  python -I eval_gap_sweep.py
"""
import os, json, zlib, math, time, importlib.util
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
V1 = _load("floor_v1"); V2 = _load("floor_v2"); LP = _load("eval_lp"); SW = _load("eval_sweep")
import numpy as np, pandas as pd, torch

R = [json.loads(l) for l in open("./data/gap/runs.jsonl")]
print("instances", len(R), flush=True)


def lb_int(x): return float(np.ceil(x - 1e-6))


def sweep():
    path = os.path.join(HERE, "results_sweep", "gap.csv")
    if os.path.exists(path): return pd.read_csv(path)
    gbm, qr, c = LP.train_baselines()
    m1 = V1.FloorNet(); m1.load_state_dict(torch.load(os.path.join(HERE, "model_v1b.pt"))); m1.eval()
    m2 = V2.FloorNetLB(); m2.load_state_dict(torch.load(os.path.join(HERE, "model_v2.pt"))); m2.eval()
    rows = []; t0 = time.time()
    for r in R:
        v = np.array(r["values"], float); L = float(r["opt"]); H = float(np.median(v) - L); tid = "gap_" + r["name"]
        if H <= 0: continue
        rr = np.random.default_rng(zlib.crc32(tid.encode()))
        for k in SW.KS:
            y = v[np.argsort(rr.random((SW.REPS, len(v))), 1)[:, :k]]; reach = float(np.mean(y.min(1) <= L + 1e-9))
            for g in SW.GAMMAS:
                LB = np.full(SW.REPS, np.nan) if g is None else np.full(SW.REPS, L - g * H)
                est = SW.estimates(y, LB, (gbm, qr, c, m1, m2))
                rec = dict(dataset="gap", task_id=tid, group=tid, tag=r["tag"], k=k, gamma=-1.0 if g is None else g, H=H, L=L, reach=reach,
                           g_weak=(L - lb_int(r["lp"])) / H, g_strong=(L - lb_int(r["dual10"])) / H)
                for e, Lh in est.items(): rec[e] = float(np.median(np.abs(Lh - L) / H))
                rows.append(rec)
        print(r["name"], round(time.time() - t0), flush=True)
    d = pd.DataFrame(rows); d.to_csv(path, index=False); return d


def q(k, b): return (2 * (1 - 2 ** (-1 / k))) ** (1 / b)


def main():
    d = sweep()
    nb = d[d.gamma == -1]
    g = nb.groupby("k").E1_min.median(); b5 = math.log(2 * (1 - 2 ** (-1 / 5))) / math.log(g[5])
    bk = {k: math.log(2 * (1 - 2 ** (-1 / k))) / math.log(g[k]) for k in g.index}
    print("\ngamma*_min:", g.round(3).to_dict(), " beta5", round(b5, 2), " forecast k10", round(q(10, b5), 3), " k20", round(q(20, b5), 3),
          " beta_k", {k: round(v, 2) for k, v in bk.items()})
    t = d[(d.k == 10) & (d.gamma >= 0)].groupby("gamma")[["E1_min", "E2_lb", "E5_ratio", "E8_v1b", "E9_v2", "E7_gbm"]].median()
    print("\nk=10 sweep:"); print(t.round(3).to_string())
    env = d[(d.k == 10) & (d.gamma >= 0)].groupby("gamma")[["E4_maxlb_spacing", "E5_ratio", "E6_qr", "E7_gbm", "E9_v2"]].median().min(1)
    print("envelope:", env.round(3).to_dict())
    cr = [gm for gm in env.index if t.loc[gm, "E2_lb"] > env.loc[gm]]
    print("envelope crossover (first grid gamma):", min(cr) if cr else None)
    print("no-bound k=10:", nb[nb.k == 10][["E1_min", "E3_spacing", "E6_qr", "E7_gbm", "E8_v1b"]].median().round(3).to_dict())
    print("gamma=3 k=10:", d[(d.k == 10) & (d.gamma == 3)][["E5_ratio", "E7_gbm", "E9_v2"]].median().round(3).to_dict())
    one = d[(d.k == 10) & (d.gamma == -1)]
    print("gamma_real median LP / HiGHS10:", round(one.g_weak.median(), 3), round(one.g_strong.median(), 3),
          " share LP < 0.42 gamma*_min:", round(float(np.mean(one.g_weak < 0.42 * one.E1_min)), 2), " share LP < gamma*_min:", round(float(np.mean(one.g_weak < one.E1_min)), 2))
    rel_lp = [(r["opt"] - lb_int(r["lp"])) / r["opt"] * 100 for r in R]; rel_h = [(r["opt"] - lb_int(r["dual10"])) / r["opt"] * 100 for r in R]
    print("rel gap LP % median", round(float(np.median(rel_lp)), 2), " LP exact", sum(x <= 1e-9 for x in rel_lp),
          " | HiGHS10 rel % median", round(float(np.median(rel_h)), 3), " exact", sum(x <= 1e-9 for x in rel_h), "of", len(R))


if __name__ == "__main__":
    main()
