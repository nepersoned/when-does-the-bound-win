"""W6b (post-hoc, third review round): Cooke's estimator on exactly the draws of the X1 sweep (same seeds and draw
order as eval_sweep.run), k=10, no bound, so that it can be a column of Table 6. E1 and E8 are recomputed as a check.
  FLOOR_DATA=./data/processed python -I eval_w6b.py
"""
import os, zlib, importlib.util
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
V1 = _load("floor_v1"); SW = _load("eval_sweep")
import numpy as np, pandas as pd, torch

m1 = V1.FloorNet(); m1.load_state_dict(torch.load(os.path.join(HERE, "model_v1b.pt"))); m1.eval()
rows = []
for name, tasks, replace in SW.datasets():
    for tid, grp, f, L, lbw, lbs in tasks:
        v = np.load(f, allow_pickle=False).astype(float); v = v[np.isfinite(v)]
        Lt = float(v.min()) if L is None else L; H = float(np.median(v) - Lt)
        if H <= 0 or len(v) < 6:
            continue
        r = np.random.default_rng(zlib.crc32(tid.encode()))
        for k in SW.KS:                      # replay the sweep's draws in the same order
            if not replace and k >= len(v):
                continue
            y = v[r.integers(0, len(v), (SW.REPS, k))] if replace else v[np.argsort(r.random((SW.REPS, len(v))), 1)[:, :k]]
            if k != 10:
                continue
            m = y.min(1); b = V1.baselines(y)
            est = {"E1": m, "cooke": np.minimum(b["cooke"], m), "E8": np.minimum(V1.nn_floor(m1, y)[:, 1], m)}
            rows.append(dict(bed=grp if name == "factory" else name, grp=tid if name == "factory" else grp, task_id=tid,
                             **{e: float(np.median(np.abs(x - Lt) / H)) for e, x in est.items()}))
    print(name, "done", flush=True)
d = pd.DataFrame(rows); os.makedirs(os.path.join(HERE, "results_w5"), exist_ok=True)
d.to_csv(os.path.join(HERE, "results_w5", "cooke_same_draws.csv"), index=False)
print(d.groupby(["bed", "grp"])[["E1", "cooke", "E8"]].median().groupby("bed").median().round(3).to_string())
