"""Calibration-size curve for the guide (v18 external review): 5, 10, 15 solved calibration instances, paired 95% verdicts
against the hindsight best, on the original classes with enough instances. Output: results_w8/calcurve.log / .csv.
  python -I -u calcurve.py
"""
import os, importlib.util, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(n, f):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
GE = _load("ge", "guide_e2e.py"); V18 = _load("v18", "v18_analysis.py")
import numpy as np, pandas as pd

if __name__ == "__main__":
    rows = []
    for name, U in GE.classes():
        if isinstance(U, dict): continue          # Weise: 4 instances only
        for nc in (5, 10, 15):
            if len(U) - nc < 8: continue
            o = V18.run_cell(name, U, nc); o["ncal"] = nc; o["n"] = len(U); rows.append(o)
            print(f"{name:32s} ncal {nc:2d} n {len(U):3d} | guide {o['guide']:.3f} best {o['pick']:.3f} oracle {o['oracle_c']:.3f} | paired {o['v_guide']}, median {o['plain_guide']}", flush=True)
    D = pd.DataFrame(rows); D.to_csv(os.path.join(HERE, "results_w8", "calcurve.csv"), index=False)
    for nc in (5, 10, 15):
        g = D[D.ncal == nc]
        print(f"ncal {nc}: {len(g)} pairs, paired {g.v_guide.value_counts().to_dict()}, median guide-best {np.median(g.guide - g.pick):+.3f}, guide-oracle {np.median(g.guide - g.oracle_c):+.3f}")
