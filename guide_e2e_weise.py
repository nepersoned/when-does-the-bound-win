"""Weise JSSP in the guide test: all four leave-one-instance-out folds (calibrate on three instances, test on the fourth). Post hoc.
  python -I -u guide_e2e_weise.py
"""
import os, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
s_ = importlib.util.spec_from_file_location("ge", os.path.join(HERE, "guide_e2e.py")); GE = importlib.util.module_from_spec(s_); s_.loader.exec_module(GE)
import numpy as np, pandas as pd
w = pd.read_csv(os.path.join(GE.DATA, "index_weise.csv")); w = w[w.opt.notna()]
for b in ("weak", "strong"):
    U = {}
    for t in w.itertuples():
        v = np.load(os.path.join(GE.DATA, "weise_tasks", t.task_id + ".npy")).astype(float)
        x = GE.RP.inst(v, t.task_id + b, float(t.opt), float(t.lb if b == "weak" else t.lb_strong))
        if x: U.setdefault(t.inst, []).append(x)
    for test in U:
        cal = [x for k, u in U.items() if k != test for x in u]; te = U[test]
        exact = np.mean([x["gamma"] <= 1e-12 for x in cal]) > 0.5
        ci = int(np.argmin(np.median(np.stack([x["blend"] for x in cal]), 0)))
        f = lambda fn: float(np.median([fn(x) for x in te]))
        r = dict(bound=f(lambda x: x["gamma"]), mn=f(lambda x: x["gmin"]), E5=f(lambda x: x["blend"][GE.E5I]), E8=f(lambda x: x["E8err"]), cal=f(lambda x: x["blend"][ci]))
        guide = r["bound"] if exact else r["cal"]
        print(f"Weise {b:6s} test {test:6s}: step1 {exact}, c {GE.CS[ci]:.2f} | guide {guide:.3f} | bound {r['bound']:.3f} min {r['mn']:.3f} E5 {r['E5']:.3f} E8 {r['E8']:.3f}", flush=True)
