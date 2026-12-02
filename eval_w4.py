"""W4/W5 (post-hoc, after external reviews).
A. Classical bound-free estimators added: Cooke (1979) and 3-parameter Weibull by maximum product of spacings
   (Cheng & Amin 1983), against minimum, spacing and the learned E8, k = 10, no bound, same draws.
   Subsamples for speed: COCO 300 tasks, Weise 300 tasks, all others in full; 30 draws per task.
B. Tasks with H = 0 (most runs optimal; excluded from the gap analysis): how often the optimum is hit and how often
   the bound certifies it (m <= LB), for k = 5, 10, 20.
  python -I eval_w4.py
"""
import os, zlib, importlib.util
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
V1 = _load("floor_v1"); SW = _load("eval_sweep")
import numpy as np, pandas as pd, torch

OUT = os.path.join(HERE, "results_w4"); os.makedirs(OUT, exist_ok=True)
m1 = V1.FloorNet(); m1.load_state_dict(torch.load(os.path.join(HERE, "model_v1b.pt"))); m1.eval()
CAP = {"coco": 300, "weise": 300}
REPS, K = 30, 10


def part_a():
    rows = []
    for name, tasks, replace in SW.datasets():
        if name in CAP:
            rr = np.random.default_rng(7); tasks = [tasks[i] for i in rr.choice(len(tasks), min(CAP[name], len(tasks)), replace=False)]
        for tid, grp, f, L, lbw, lbs in tasks:
            v = np.load(f, allow_pickle=False).astype(float); v = v[np.isfinite(v)]
            Lt = float(v.min()) if L is None else L; H = float(np.median(v) - Lt)
            if H <= 0 or (not replace and K >= len(v)):
                continue
            r = np.random.default_rng(zlib.crc32(tid.encode()) + 3)
            y = v[r.integers(0, len(v), (REPS, K))] if replace else v[np.argsort(r.random((REPS, len(v))), 1)[:, :K]]
            m = y.min(1); b = V1.baselines(y)
            est = {"E1_min": m, "E3_spacing": np.minimum(b["spacing"], m), "C1_cooke": np.minimum(b["cooke"], m),
                   "C2_weibull_mps": np.minimum(V1.weibull_mps(y), m), "E8_v1b": np.minimum(V1.nn_floor(m1, y)[:, 1], m)}
            bed = grp if name == "factory" else name
            rows.append(dict(bed=bed, group=grp, task_id=tid, **{e: float(np.median(np.abs(x - Lt) / H)) for e, x in est.items()}))
        print(name, "A done", flush=True)
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "classical.csv"), index=False)
    cols = ["E1_min", "E3_spacing", "C1_cooke", "C2_weibull_mps", "E8_v1b"]
    print("\nA. median error |Lhat-L|/H, k=10, no bound (task -> group -> bed medians)")
    print(d.groupby(["bed", "group"])[cols].median().groupby("bed").median().round(3).to_string())


def part_b():
    fx = pd.read_csv(os.path.join(SW.DATA, "index_factory_lp.csv")); rows = []
    for t in fx.itertuples():
        v = np.load(os.path.join(SW.DATA, "factory_tasks", t.task_id + ".npy")).astype(float)
        if np.median(v) - t.opt > 0:
            continue
        r = np.random.default_rng(zlib.crc32(t.task_id.encode()) + 4)
        for k in (5, 10, 20):
            y = v[np.argsort(r.random((200, len(v))), 1)[:, :k]]; m = y.min(1)
            hit = m <= t.opt
            rows.append(dict(family=t.family, task_id=t.task_id, k=k, hit=hit.mean(),
                             cert_weak=float(np.mean(m <= t.lb)), cert_strong=float(np.mean(m <= t.lb_strong)),
                             cert_strong_given_hit=float(np.mean(m[hit] <= t.lb_strong)) if hit.any() else np.nan))
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "h0.csv"), index=False)
    print("\nB. tasks with H = 0:", d.task_id.nunique(), "by family", d.drop_duplicates("task_id").family.value_counts().to_dict())
    print(d.groupby(["family", "k"])[["hit", "cert_weak", "cert_strong", "cert_strong_given_hit"]].mean().round(3).to_string())


if __name__ == "__main__":
    part_b(); part_a()
