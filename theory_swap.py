"""Does swapping L for an estimate change the floor theory's verdicts?
  python -I theory_swap.py
"""
import os, zlib, importlib.util
os.environ["V3VER"] = "v3b"
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
V1 = _load("floor_v1"); V3 = _load("floor_v3")
import numpy as np, pandas as pd, torch

DATA = V1.DATA; OUT = os.path.join(HERE, "results_theory_swap"); os.makedirs(OUT, exist_ok=True)
REPS = 100


def beta_at(vs, L, q=0.02):
    n = len(vs); j = np.arange(2, max(int(q * n), 6)); j = j[j < n]
    x = vs[j] - L; ok = (x > 0) & np.isfinite(x)
    if ok.sum() < 4:
        return np.nan
    lx = np.log(x[ok])
    if np.ptp(lx) <= 0:
        return np.nan
    return float(np.polyfit(lx, np.log(j[ok] / n), 1)[0])


def tables():
    v1 = V1.FloorNet(); v1.load_state_dict(torch.load(os.path.join(HERE, "model_v1b.pt"))); v1.eval()
    idx = pd.read_csv(os.path.join(DATA, "index.csv")); rows = []
    for _, t in idx.iterrows():
        v = np.sort(np.load(os.path.join(DATA, "tasks", t.task_id + ".npy")).astype(float)); L = v[0]
        bt = beta_at(v, L)
        if not np.isfinite(bt):
            continue
        r = np.random.default_rng(zlib.crc32(t.task_id.encode()))
        for k in (5, 10, 20):
            y = v[r.integers(0, len(v), (REPS, k))]
            est = {"v1b": V1.nn_floor(v1, y)[:, 1], "spacing": V1.baselines(y)["spacing"], "naive": y.min(1)}
            for name, Lh in est.items():
                b = np.array([beta_at(v, l) for l in Lh])
                ok = np.isfinite(b)
                rows.append(dict(task_id=t.task_id, cluster=t.cluster, k=k, est=name, beta_true=bt,
                                 agree=float(np.mean((b[ok] < 2) == (bt < 2))) if ok.any() else np.nan,
                                 logerr=float(np.median(np.abs(np.log(b[ok] / bt)))) if ok.any() else np.nan,
                                 valid=float(ok.mean())))
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "tables.csv"), index=False)
    print("tables with finite true beta:", d.task_id.nunique(), "| true beta<2 share:",
          round((d.drop_duplicates("task_id").beta_true < 2).mean(), 3))
    print("ALL: agreement (mean over tables), |log beta ratio| median, valid share")
    print(d.groupby(["k", "est"])[["agree", "logerr", "valid"]].agg({"agree": "mean", "logerr": "median", "valid": "mean"}).round(3).unstack("est").to_string())
    near = d[(d.beta_true >= 1) & (d.beta_true <= 4)]
    print("NEAR 2 (true beta in [1,4]) tables:", near.task_id.nunique())
    print(near.groupby(["k", "est"])[["agree", "logerr"]].agg({"agree": "mean", "logerr": "median"}).round(3).unstack("est").to_string())


def atoms():
    m3 = V3.FloorNetV3(); m3.load_state_dict(torch.load(os.path.join(HERE, "model_v3b.pt"))); m3.eval()
    idx = pd.read_csv(os.path.join(DATA, "index_factory.csv")); rows = []
    for _, t in idx.iterrows():
        v = np.load(os.path.join(DATA, "factory_tasks", t.task_id + ".npy")).astype(float)
        atom = bool((v <= t.opt).any())
        r = np.random.default_rng(zlib.crc32(t.task_id.encode()) + 7)
        for k in (5, 10, 20):
            y = v[r.integers(0, len(v), (REPS, k))]
            fl, pr = V3.predict(m3, y, np.full(REPS, float(t.lb)))
            cert = y.min(1) <= t.lb
            call = (pr > 0.5) | cert
            rows.append(dict(family=t.family, k=k, atom=atom, said_atom=call.mean(), cert_only=cert.mean()))
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "atoms.csv"), index=False)
    for (fam, k), g in d.groupby(["family", "k"]):
        acc = np.where(g.atom, g.said_atom, 1 - g.said_atom).mean()
        acc_c = np.where(g.atom, g.cert_only, 1 - g.cert_only).mean()
        miss = (1 - g[g.atom].said_atom).mean() if g.atom.any() else np.nan
        false = g[~g.atom].said_atom.mean() if (~g.atom).any() else np.nan
        print(fam, k, "atom share", round(g.atom.mean(), 3), "| acc v3b+cert", round(acc, 3), "cert only", round(acc_c, 3),
              "| missed atoms", round(miss, 3), "false atoms", round(false, 3))


if __name__ == "__main__":
    tables(); atoms()
