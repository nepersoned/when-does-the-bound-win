"""Facility-location transfer analysis (test 6). Output: results_w8/cfl_analysis.log.   python -I -u cfl_analysis.py"""
import os, json, importlib.util, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(n, f):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
RP = _load("rp", "rho_proxy.py"); HA = _load("ha", "homog_analysis.py"); V18 = _load("v18", "v18_analysis.py")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
D = "./data/cfl"; CS = RP.CS


def build():
    idx = {r["name"]: r for r in map(json.loads, open(D + "/index.jsonl")) if r["opt"] is not None}
    runs, dual, lp = {}, {}, {}
    for r in map(json.loads, open(D + "/runs.jsonl")):
        if "error" in r or r["name"] not in idx: continue
        if r.get("relax"): lp[r["name"]] = r["val"]; continue
        if r["limit"] == 30.0: dual[(r["name"], "dual30")] = r["dual"]; continue
        if r["limit"] == 3.0 and r["seed"] == 0: dual[(r["name"], "dual3")] = r["dual"]
        if r["val"] is not None: runs.setdefault((r["name"], "T0.5" if r["limit"] == 0.5 else "T3"), []).append(r["val"])
    cells = {}; drop = []
    for n, rec in idx.items():
        L = float(rec["opt"])
        for rt in ("T0.5", "T3"):
            v = runs.get((n, rt), [])
            if len(v) < 20: drop.append((n, rt, len(v))); continue
            v = np.asarray(v, float)
            if np.median(v) - L <= 1e-7 * max(1, abs(L)): drop.append((n, rt, "H=0")); continue
            for bk in ("lp", "dual3", "dual30"):
                LB = lp.get(n) if bk == "lp" else dual.get((n, bk))
                if LB is None or not np.isfinite(LB): continue
                x = RP.inst(v, f"cfl_{n}_{rt}_{bk}", L, min(float(LB), L))
                if x: x["v"] = v; cells.setdefault((rec["set"], f"{rt}/{bk}"), []).append(x)
    return cells, drop


if __name__ == "__main__":
    cells, drop = build(); print("dropped", len(drop), drop[:10])
    info, Dp = HA.pairs(cells)
    for k, I in sorted(info.items()):
        print(f"cell {k}: n {len(I['T'])}, rho {I['rho']:.2f}, gamma {I['gamma']:.3f}, gamma*min {np.median([t['gmin'] for t in I['T']]):.3f}, H-ratio {I['H']:.2f}, best c {I['c']:.2f}")
    calH = [I["H"] for k, I in info.items() if k[0] == "cal"]; nh = sum(h <= 2 for h in calH)
    print(f"F1 calibration H-ratios {[round(h, 2) for h in calH]}: {nh} of {len(calH)} <= 2 ->", "HELD" if nh >= 4 else "FAILED")
    s = spearmanr(Dp.rho_mm.replace(np.inf, 1e6), Dp.regret)[0]; sg = spearmanr(Dp.gamma_mm.replace(np.inf, 1e6), Dp.regret)[0]
    print(f"F2 Spearman(rho-mismatch, regret) = {s:.3f} ->", ("HELD" if s >= 0.5 else "FAILED") if nh >= 4 else "not applicable (F1 failed)")
    gm = {rt: np.median([np.median([t["gmin"] for t in I["T"]]) for k, I in info.items() if k[1].startswith(rt + "/")]) for rt in ("T0.5", "T3")}
    print(f"F3 rho {s:.3f} vs gamma {sg:.3f}; gamma*min by run type {gm} ->", "HELD" if (s > sg and abs(gm['T0.5'] - gm['T3']) >= 0.1) else "FAILED")
    d, lo, hi = V18.boot_diff(cells); print(f"[descr] Spearman difference {d:+.2f}, 95% instance bootstrap [{lo:+.2f}, {hi:+.2f}]")
    near = Dp[Dp.rho_mm <= np.log(1.5)]; far = Dp[Dp.rho_mm > np.log(3)]
    print(f"[descr] regret within x1.5: {np.median(near.regret) if len(near) else np.nan:.3f} ({len(near)}), beyond x3: {np.median(far.regret) if len(far) else np.nan:.3f} ({len(far)}); "
          f"c vs rho {spearmanr([I['rho'] for I in info.values()], [I['c'] for I in info.values()])[0]:.2f}; rho range {min(I['rho'] for I in info.values()):.2f}-{max(I['rho'] for I in info.values()):.2f}")
    wins = 0; res = []
    for ty in sorted({k[1] for k in cells}):
        U = [[t] for st in ("cal", "tgt") for t in cells.get((st, ty), [])]; o = V18.run_cell(f"CFL {ty}", U); res.append(o)
        wins += o["plain_guide"] == "better"
    print(pd.DataFrame(res).round(3).to_string(index=False))
    print(f"F4 guide better than pick on {wins} of {len(res)} cells ->", "HELD" if wins >= 4 else "FAILED")
    rng = np.random.default_rng(7); out5 = []
    for t in [t for v in cells.values() for t in v]:
        v = np.asarray(t["v"]); idx = rng.permutation(len(v)); a, b = v[idx[:15]], v[idx[15:]]
        Ha = float(np.median(a) - t["L"])
        if Ha <= 0 or len(b) < 10: continue
        ma = np.array([a[rng.choice(len(a), 10, replace=False)].min() for _ in range(200)]); g_a = float(np.median((ma - t["L"]) / Ha))
        rho_a = ((t["L"] - t["LB"]) / Ha) / g_a if g_a > 0 else np.inf
        mb = np.array([b[rng.choice(len(b), 10, replace=False)].min() for _ in range(200)])
        est = t["LB"] + CS[:, None] * (mb - t["LB"])[None, :]
        err = np.median(np.abs(np.minimum(np.maximum(est, t["LB"]), mb[None, :]) - t["L"]), 1); cb = float(CS[int(np.argmin(err))])
        if 0 < cb < 1 and np.isfinite(rho_a): out5.append((rho_a / (1 + rho_a), cb))
    o5 = np.array(out5); s5 = spearmanr(o5[:, 0], o5[:, 1])[0]
    print(f"F5 split-half per instance, n {len(o5)}: Spearman {s5:.3f}, median |diff| {np.median(np.abs(o5[:, 0] - o5[:, 1])):.3f} ->", "HELD" if s5 >= 0.7 else "FAILED")
