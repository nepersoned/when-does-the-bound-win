"""Rho vs gamma on the TSP with 2 heuristics x 2 real bounds. Output: results_w8/tsp4.log.
  python -I -u tsp4.py
"""
import os, importlib.util, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(n, f):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
RP = _load("rp", "rho_proxy.py"); HA = _load("ha", "homog_analysis.py")
import numpy as np
from scipy.stats import spearmanr

if __name__ == "__main__":
    cells = {}
    for runs in ("2opt", "ils"):
        for b in ("weak", "hk"):
            sm, lg = RP.tsp(b, runs); x, y = HA.halves(lg)
            cells[("cal", f"{runs}/{b}")] = x; cells[("tgt", f"{runs}/{b}")] = y
    info, D = HA.pairs(cells)
    for k, I in sorted(info.items()):
        print(f"cell {k}: n {len(I['T'])}, rho {I['rho']:.2f}, gamma {I['gamma']:.3f}, gamma*min {np.median([t['gmin'] for t in I['T']]):.3f}, c {I['c']:.2f}")
    off = D[D.cal != D.tgt]
    print(off[["cal", "tgt", "rho_mm", "gamma_mm", "regret"]].round(3).to_string(index=False))
    s = spearmanr(off.rho_mm.replace(np.inf, 1e6), off.regret)[0]; g = spearmanr(off.gamma_mm.replace(np.inf, 1e6), off.regret)[0]
    rng = np.random.default_rng(41); bs = []
    def stat(sample):
        _, D_ = HA.pairs(sample); D_ = D_[D_.cal != D_.tgt]
        return spearmanr(D_.rho_mm.replace(np.inf, 1e6), D_.regret)[0] - spearmanr(D_.gamma_mm.replace(np.inf, 1e6), D_.regret)[0]
    for _ in range(300):
        v = stat({k: [x[i] for i in rng.integers(0, len(x), len(x))] for k, x in cells.items()})
        if np.isfinite(v): bs.append(v)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"T1 different-type {len(off)} pairs: rho {s:.3f} vs gamma {g:.3f}; difference {s - g:+.3f} [{lo:+.3f}, {hi:+.3f}] ->", "HELD" if (s > g and lo > 0) else "FAILED")
