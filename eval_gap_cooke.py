"""Cooke's estimator on the GAP sweep draws (k = 10, no bound), replaying eval_gap_sweep's draw order. Post hoc (v12).
  python -I eval_gap_cooke.py
"""
import os, json, zlib, importlib.util
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
V1 = _load("floor_v1"); SW = _load("eval_sweep")
import numpy as np
out = []
for l in open("./data/gap/runs.jsonl"):
    r = json.loads(l); v = np.array(r["values"], float); L = float(r["opt"]); H = float(np.median(v) - L); tid = "gap_" + r["name"]
    if H <= 0: continue
    rr = np.random.default_rng(zlib.crc32(tid.encode()))
    for k in SW.KS:
        y = v[np.argsort(rr.random((SW.REPS, len(v))), 1)[:, :k]]
        if k == 10:
            m = y.min(1); b = V1.baselines(y)
            out.append((float(np.median(np.abs(m - L) / H)), float(np.median(np.abs(np.minimum(b["cooke"], m) - L) / H))))
o = np.array(out); print("n", len(o), "E1", round(float(np.median(o[:, 0])), 3), "cooke", round(float(np.median(o[:, 1])), 3))
