"""W1 (post-hoc, after external reviews): theoretical crossover = bound vs minimum.
gamma*_min(k) = median error of the minimum (bound-only error is gamma). Compare with q_k(beta) of Proposition 1.
  - per test bed: fit beta on k = 5 and 20 (COCO: k = 5) and predict k = 10 out of sample;
  - exhaustive tables: per-task beta from the full table (exact L), predicted q_k vs observed per task.
  - regret of the bound-only rule against the best fixed estimator at each gamma (k = 10).
  python -I eval_w1.py
"""
import os, math, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.stats import spearmanr

def q(k, b):
    return (2 * (1 - 2 ** (-1 / k))) ** (1 / b)

d = pd.concat([pd.read_csv(os.path.join(HERE, "results_sweep", f)) for f in os.listdir(os.path.join(HERE, "results_sweep")) if f.endswith(".csv")])
d["bed"] = np.where(d.dataset == "factory", d.group, d.dataset)
nb = d[d.gamma == -1]
obs = nb.groupby(["bed", "k", "group"]).E1_min.median().groupby(["bed", "k"]).median()

print("1. bound-vs-minimum crossover = median error of the minimum; beta fitted out of sample")
rows = []
for bed in ["coco", "tables", "rcpsp", "jsp", "weise"]:
    o = obs.loc[bed]; ks = list(o.index)
    fit_k = [k for k in ks if k != 10]
    def loss(b):
        return sum((math.log(q(k, b)) - math.log(o[k])) ** 2 for k in fit_k)
    bs = np.exp(np.linspace(np.log(0.2), np.log(20), 2000)); b = bs[np.argmin([loss(x) for x in bs])]
    rows.append(dict(test_bed=bed, beta_fit=round(b, 2), **{f"obs_k{k}": round(o[k], 3) for k in ks},
                     pred_k10=round(q(10, b), 3)))
print(pd.DataFrame(rows).to_string(index=False))

print("\n2. exhaustive tables: per-task beta from the full table")
_s = importlib.util.spec_from_file_location("ts", os.path.join(HERE, "theory_swap.py"))
ts = importlib.util.module_from_spec(_s); _s.loader.exec_module(ts)
DATA = "./data/processed"
idx = pd.read_csv(os.path.join(DATA, "index.csv")); recs = []
tab = d[(d.dataset == "tables") & (d.gamma == -1)]
for t in idx.itertuples():
    v = np.sort(np.load(os.path.join(DATA, "tasks", t.task_id + ".npy")).astype(float))
    b = ts.beta_at(v, v[0])
    if not np.isfinite(b) or b <= 0:
        continue
    for k in (5, 10, 20):
        r = tab[(tab.task_id == t.task_id) & (tab.k == k)]
        if len(r):
            recs.append((t.task_id, k, b, q(k, b), float(r.E1_min.iloc[0])))
p = pd.DataFrame(recs, columns=["task", "k", "beta", "pred", "obs"])
for k, g in p.groupby("k"):
    rho = spearmanr(g.pred, g.obs).correlation
    print(f"k={k}: tasks {len(g)}, median beta {g.beta.median():.2f}, median pred {g.pred.median():.3f}, "
          f"median obs {g.obs.median():.3f}, median log-ratio obs/pred {np.median(np.log(g.obs/g.pred)):.2f}, Spearman {rho:.2f}")

print("\n3. regret of bound-only vs best FIXED estimator (chosen once per test bed over all gamma), k=10")
EST = ["E1_min", "E3_spacing", "E5_ratio", "E6_qr", "E7_gbm", "E8_v1b", "E9_v2"]
k10 = d[(d.k == 10) & (d.gamma >= 0)]
for bed, g in k10.groupby("bed"):
    t = g.groupby(["gamma", "group"])[["E2_lb"] + EST].median().groupby("gamma").median()
    best_fixed = t[EST].mean().idxmin()
    reg = (t.E2_lb - t[best_fixed]).round(3).to_dict()
    print(bed, "best fixed estimator:", best_fixed, "| bound-only minus it, by gamma:", reg)
