"""W6a (post-hoc, third review round), from the X1 sweep CSVs only:
1. bootstrap CIs (resampling groups) for gamma*_min (Table 2) and for the regret rows (Table 3), k=10;
2. held-out beta forecast: beta from 20% of groups at k=5, forecast held-out groups at k=10, 20;
3. loose bounds: E7/E9 at gamma=3 against E8 (k=10);
4. gamma_real aggregated task -> group -> overall (as all errors).
"""
import os, math, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.concat([pd.read_csv(os.path.join(HERE, "results_sweep", f)) for f in os.listdir(os.path.join(HERE, "results_sweep")) if f.endswith(".csv")])
d["bed"] = np.where(d.dataset == "factory", d.group, d.dataset)
d["grp"] = np.where(d.dataset == "factory", d.task_id, d.group)   # JSP/RCPSP: each instance is its own group
rng = np.random.default_rng(7); B = 1000
q = lambda k, b: (2 * (1 - 2 ** (-1 / k))) ** (1 / b)
ib = lambda k, e: math.log(2 * (1 - 2 ** (-1 / k))) / math.log(e)

def boot(series_by_grp):
    g = series_by_grp.values; idx = rng.integers(0, len(g), (B, len(g)))
    return np.percentile(np.median(g[idx], 1), [2.5, 97.5])

print("1a. gamma*_min with 95% group-bootstrap CI")
nb = d[d.gamma == -1]
for bed in ["coco", "tables", "jsp", "weise", "rcpsp"]:
    s = []
    for k in (5, 10, 20):
        x = nb[(nb.bed == bed) & (nb.k == k)].groupby("grp").E1_min.median()
        if len(x): lo, hi = boot(x); s.append(f"k={k}: {x.median():.3f} [{lo:.3f},{hi:.3f}] n={len(x)}")
    print(bed, " | ".join(s))

print("\n1b. regret at k=10 (bound minus estimator) with CI")
k10 = d[(d.k == 10) & (d.gamma >= 0)]
for bed in ["coco", "tables", "jsp", "weise", "rcpsp"]:
    for est in ["E5_ratio", "E8_v1b"]:
        row = []
        for gm in (0.0, 0.03, 0.1, 0.3, 1.0):
            x = k10[(k10.bed == bed) & (k10.gamma == gm)].groupby("grp")[["E2_lb", est]].median()
            dd = x.E2_lb - x[est]; lo, hi = boot(dd); row.append(f"{dd.median():+.2f}[{lo:+.2f},{hi:+.2f}]")
        print(bed, est, " ".join(row))

print("\n2. held-out beta forecast (20% of groups calibrate beta at k=5; median over 200 splits of |obs-forecast| on held-out)")
for bed in ["coco", "tables", "jsp", "weise", "rcpsp"]:
    g5 = nb[(nb.bed == bed) & (nb.k == 5)].groupby("grp").E1_min.median()
    out = {10: [], 20: []}
    for _ in range(200):
        grps = g5.index.values; cal = rng.choice(grps, max(1, int(round(0.2 * len(grps)))), replace=False)
        b = ib(5, g5[cal].median())
        for k in (10, 20):
            x = nb[(nb.bed == bed) & (nb.k == k) & ~nb.grp.isin(cal)].groupby("grp").E1_min.median()
            if len(x): out[k].append((x.median(), q(k, b)))
    print(bed, {k: (round(float(np.median([o for o, f in v])), 3), round(float(np.median([f for o, f in v])), 3),
                    round(float(np.median([abs(o - f) for o, f in v])), 3)) for k, v in out.items() if v})

print("\n3. loose bound, k=10: E7 and E9 at gamma=3 vs E8 (bound-free)")
g3 = d[(d.k == 10) & (d.gamma == 3.0)]
print(g3.groupby(["bed", "grp"])[["E7_gbm", "E9_v2", "E8_v1b", "E5_ratio"]].median().groupby("bed").median().round(3).to_string())
g1 = d[(d.k == 10) & (d.gamma == 1.0)]
print("gamma=1:"); print(g1.groupby(["bed", "grp"])[["E7_gbm", "E9_v2", "E8_v1b", "E5_ratio"]].median().groupby("bed").median().round(3).to_string())

print("\n4. gamma_real task -> group -> overall")
t = d[(d.k == 10) & (d.gamma == -1)].drop_duplicates("task_id")
for bed in ["jsp", "rcpsp", "weise"]:
    x = t[t.bed == bed].groupby("group" if bed == "weise" else "grp")[["g_weak", "g_strong"]].median()
    print(bed, x.median().round(3).to_dict(), "task-level", t[t.bed == bed][["g_weak", "g_strong"]].median().round(3).to_dict())
