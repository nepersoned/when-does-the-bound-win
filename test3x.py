"""Rho vs gamma with real bounds only on the test-3 GAP instances, 5 run configurations x 3 bounds.
Output: results_w8/test3x.log / .csv.   python -I -u test3x.py
"""
import os, json, importlib.util, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(n, f):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
RP = _load("rp", "rho_proxy.py"); HA = _load("ha", "homog_analysis.py"); V18 = _load("v18", "v18_analysis.py")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
LOC = "./data"


if __name__ == "__main__":
    own = {r["name"]: r for r in map(json.loads, open(LOC + "/gap_rho3/runs.jsonl"))}
    hr, dual, lp = {}, {}, {}
    for r in map(json.loads, open(LOC + "/gaphighs/runs.jsonl")):
        if "gaprho3" not in r["name"] or "error" in r: continue
        if r.get("relax"): lp[r["name"]] = r["val"]; continue
        if r["limit"] == 30.0: dual[(r["name"], "dual30")] = r["dual"]; continue
        if r["limit"] == 5.0 and r["seed"] == 0: dual[(r["name"], "dual5")] = r["dual"]
        if r["val"] is not None: hr.setdefault((r["name"], "HiGHS1" if r["limit"] == 1.0 else "HiGHS5"), []).append(r["val"])
    cells = {}
    for n, r in own.items():
        L = float(r["opt"]); half = r["set"]
        bounds = {"lp": float(np.ceil(r["lp"] - 1e-6)), "dual5": dual.get((n, "dual5")), "dual30": dual.get((n, "dual30"))}
        runsets = {"LS": r["ls"], "ILS5000": r["ils5000"], "PORT30": r["port30"], "HiGHS1": hr.get((n, "HiGHS1"), []), "HiGHS5": hr.get((n, "HiGHS5"), [])}
        for rk, v in runsets.items():
            v = np.asarray([x for x in v if x is not None], float)
            if len(v) < 20 or np.median(v) - L <= 1e-7 * max(1, abs(L)): continue
            for bk, LB in bounds.items():
                if LB is None or not np.isfinite(LB): continue
                LB = min(float(np.ceil(LB - 1e-6)), L)
                x = RP.inst(v, f"t3x_{n}_{rk}_{bk}", L, LB)
                if x: x["v"] = v; cells.setdefault((half, f"{rk}/{bk}"), []).append(x)
    info, Dp = HA.pairs(cells)
    for k, I in sorted(info.items()):
        print(f"cell {k}: n {len(I['T'])}, rho {I['rho']:.2f}, gamma {I['gamma']:.3f}, gamma*min {np.median([t['gmin'] for t in I['T']]):.3f}, best c {I['c']:.2f}")
    Dp["same"] = Dp.cal == Dp.tgt; Dp.to_csv(os.path.join(HERE, "results_w8", "test3x.csv"), index=False)
    rm = lambda d: d.rho_mm.replace(np.inf, 1e6); gm = lambda d: d.gamma_mm.replace(np.inf, 1e6)
    print(f"all {len(Dp)} pairs: Spearman rho {spearmanr(rm(Dp), Dp.regret)[0]:.3f}, gamma {spearmanr(gm(Dp), Dp.regret)[0]:.3f}")
    off = Dp[~Dp.same]; s, g = spearmanr(rm(off), off.regret)[0], spearmanr(gm(off), off.regret)[0]
    print(f"different-type {len(off)} pairs: Spearman rho {s:.3f}, gamma {g:.3f}")
    # bootstrap on different-type pairs: instance resampling within cells, same-type pairs dropped
    rng = np.random.default_rng(31); keys = list(cells); bs = []
    def stat(sample):
        inf_, D_ = HA.pairs(sample); D_ = D_[D_.cal != D_.tgt]
        return spearmanr(D_.rho_mm.replace(np.inf, 1e6), D_.regret)[0] - spearmanr(D_.gamma_mm.replace(np.inf, 1e6), D_.regret)[0]
    base = stat(cells)
    for _ in range(200):
        bs.append(stat({k: [v[i] for i in rng.integers(0, len(v), len(v))] for k, v in cells.items()}))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"X1 difference {base:+.3f}, 95% bootstrap [{lo:+.3f}, {hi:+.3f}] ->", "HELD" if (s > g and lo > 0) else "FAILED")
    near = off[off.rho_mm <= np.log(1.5)]; far = off[off.rho_mm > np.log(3)]
    vn = float(np.median(near.regret)) if len(near) else np.nan; vf = float(np.median(far.regret)) if len(far) else np.nan
    print(f"X2 within x1.5: {len(near)} pairs, median {vn:.3f}; beyond x3: {len(far)} pairs, median {vf:.3f} ->", "HELD" if (vn <= 0.05 and vf >= 0.10) else "FAILED")
    s3 = spearmanr([I["rho"] for I in info.values()], [I["c"] for I in info.values()])[0]
    print(f"X3 c vs rho over {len(info)} cells: {s3:.3f} ->", "HELD" if s3 >= 0.8 else "FAILED")
    gmn = [float(np.median([t['gmin'] for t in I['T']])) for I in info.values()]
    print(f"[row] pairs {len(off)} (different-type), rho {min(I['rho'] for I in info.values()):.2f}-{max(I['rho'] for I in info.values()):.2f}, gamma*min {min(gmn):.2f}-{max(gmn):.2f}")
    # gamma-matched but rho-different, and rho-matched but gamma-different (different-type)
    a = off[(off.gamma_mm <= np.log(1.25)) & (off.rho_mm > np.log(2))]; b = off[(off.rho_mm <= np.log(1.25)) & (off.gamma_mm > np.log(2))]
    print(f"[descr] gamma within x1.25 but rho > x2 apart: {len(a)} pairs, median regret {np.median(a.regret) if len(a) else np.nan:.3f}; "
          f"rho within x1.25 but gamma > x2 apart: {len(b)} pairs, median regret {np.median(b.regret) if len(b) else np.nan:.3f}")
