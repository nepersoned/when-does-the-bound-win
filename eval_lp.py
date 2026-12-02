"""Stage 2 of strong bounds + non-neural zero-shot baselines.
  python -I eval_lp.py
"""
import os, zlib, math, time, importlib.util
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
V1 = _load("floor_v1"); V2 = _load("floor_v2")
import numpy as np, pandas as pd, torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor

DATA = V1.DATA; OUT = os.path.join(HERE, "results_lp"); os.makedirs(OUT, exist_ok=True)
REPS = 200


def feats(y, LB):
    z, m, s, b, has = V2.prep(y, LB)
    k = y.shape[1]
    return np.column_stack([np.log1p(z[:, 1]), np.log1p(z[:, min(2, k - 1)]), np.log1p(z.mean(1)),
                            np.full(len(y), math.log(k)), b, has]), m, s


def train_baselines(nb=200, B=256):
    X, T, C = [], [], []
    r = np.random.default_rng(11)
    for _ in range(nb):
        k = int(r.choice([5, 7, 10, 14, 20, 30, 50]))
        y, L, LB = V2.synth(B, k)
        F, m, s = feats(y, LB)
        X.append(F); T.append(V1.to_t(m, s, L))
        ok = np.isfinite(LB) & (m - LB > 1e-12)
        C.append(np.clip((L[ok] - LB[ok]) / (m[ok] - LB[ok]), 0, 1))
    X = np.concatenate(X); T = np.concatenate(T); c = float(np.median(np.concatenate(C)))
    gbm = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, max_iter=300, random_state=0).fit(X, T)
    sub = np.random.default_rng(0).choice(len(X), 20000, replace=False)
    qr = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(X[sub], T[sub])
    print("trained baselines on", len(X), "synthetic rows; ratio c =", round(c, 3), flush=True)
    return gbm, qr, c


def from_t(model, y, LB):
    F, m, s = feats(y, LB)
    delta = np.maximum(np.exp(model.predict(F)) - V1.EPS, 0)
    return np.maximum(m - s * delta, LB)


def main():
    t0 = time.time()
    gbm, qr, c = train_baselines()
    m2 = V2.FloorNetLB(); m2.load_state_dict(torch.load(os.path.join(HERE, "model_v2.pt"))); m2.eval()
    idx = pd.read_csv(os.path.join(DATA, "index_factory_lp.csv")); rows = []
    for _, t in idx.iterrows():
        v = np.load(os.path.join(DATA, "factory_tasks", t.task_id + ".npy")).astype(float)
        L = float(t.opt); lbo = np.full(REPS, float(t.lb)); lbs = np.full(REPS, float(t.lb_strong))
        r = np.random.default_rng(zlib.crc32(t.task_id.encode()))       # same draws as the v2 evaluation
        for k in (5, 10, 20):
            y = np.array([r.choice(v, k, replace=False) for _ in range(REPS)])
            m = y.min(1); keep = m > L
            est = {"lb_only": lbs, "v2_oldLB": V2.predict(m2, y, lbo)[:, 1], "v2": V2.predict(m2, y, lbs)[:, 1],
                   "ratio": lbs + c * (m - lbs), "gbm": from_t(gbm, y, lbs), "qr": from_t(qr, y, lbs)}
            rec = dict(task_id=t.task_id, family=t.family, k=k, reach=float((~keep).mean()))
            for name, Lh in est.items():
                Lh = np.minimum(np.maximum(Lh, lbs), m)
                rec[name], _ = V1.score(m, L, Lh, keep)
                rec[name + "_pp"] = float(np.median(np.abs(Lh - L) / L * 100))
            rows.append(rec)
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "per_task.csv"), index=False)
    names = ["lb_only", "ratio", "qr", "gbm", "v2_oldLB", "v2"]
    print("|log r| median (unreached samples)"); print(d.groupby(["family", "k"])[names].median().round(3).to_string())
    print("floor error %p median (all samples)"); print(d.groupby(["family", "k"])[[n + "_pp" for n in names]].median().round(3).to_string())
    rng = np.random.default_rng(0)
    for (fam, k), g in d.groupby(["family", "k"]):
        g = g.dropna(subset=names)
        best = min(["lb_only", "ratio", "qr", "gbm"], key=lambda n: g[n].median())
        dd = (g.v2 - g[best]).values
        bs = [np.median(rng.choice(dd, len(dd))) for _ in range(2000)]
        print(fam, k, "n", len(g), "best non-NN", best, "| v2 - best median", round(np.median(dd), 3),
              np.round(np.percentile(bs, [2.5, 97.5]), 3))
    print("seconds", round(time.time() - t0))


if __name__ == "__main__":
    main()
