"""Weak LP bounds for the CFL instances (WLP: no x<=y rows, no total-capacity row; WLP2: with the
total-capacity row), then the transfer analysis on 2 run types x 2 weak bounds. Output: results_w8/cfl_weak.log.
  python -I -u cfl_weak.py
"""
import os, json, importlib.util, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(n, f):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
CG = _load("cg", "cfl_gen.py"); RP = _load("rp", "rho_proxy.py"); HA = _load("ha", "homog_analysis.py"); V18 = _load("v18", "v18_analysis.py")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
D = "./data/cfl"; CS = RP.CS


def weak_lp(seed, total_row):
    import highspy
    dem, cap, fixed, trans = CG.gen(seed, 100, 100); nc, nf = trans.shape; nx = nc * nf
    h = highspy.Highs(); h.setOptionValue("output_flag", False); inf = highspy.kHighsInf
    for _ in range(nx + nf): h.addVar(0, 1)
    h.changeColsCost(nx + nf, np.arange(nx + nf, dtype=np.int32), np.concatenate([trans.ravel(), fixed]))
    for i in range(nc):
        idx = np.array([i * nf + j for j in range(nf)], dtype=np.int32); h.addRow(1.0, 1.0, nf, idx, np.ones(nf))
    for j in range(nf):
        idx = np.array([i * nf + j for i in range(nc)] + [nx + j], dtype=np.int32); h.addRow(-inf, 0.0, nc + 1, idx, np.concatenate([dem, [-cap[j]]]))
    if total_row: h.addRow(dem.sum(), inf, nf, np.arange(nx, nx + nf, dtype=np.int32), cap)
    h.run(); return float(h.getInfo().objective_function_value)


if __name__ == "__main__":
    idx = {r["name"]: r for r in map(json.loads, open(D + "/index.jsonl")) if r["opt"] is not None}
    wl = {}
    for n, r in idx.items():
        wl[(n, "wlp")] = weak_lp(r["seed"], False); wl[(n, "wlp2")] = weak_lp(r["seed"], True)
    runs = {}
    for r in map(json.loads, open(D + "/runs.jsonl")):
        if "error" in r or r.get("relax") or r["limit"] not in (0.5, 3.0) or r["val"] is None: continue
        runs.setdefault((r["name"], "T0.5" if r["limit"] == 0.5 else "T3"), []).append(r["val"])
    cells = {}
    for n, rec in idx.items():
        L = float(rec["opt"])
        for rt in ("T0.5", "T3"):
            v = runs.get((n, rt), [])
            if len(v) < 20: continue
            v = np.asarray(v, float)
            if np.median(v) - L <= 1e-7 * max(1, abs(L)): continue
            for bk in ("wlp", "wlp2"):
                x = RP.inst(v, f"cflw_{n}_{rt}_{bk}", L, min(wl[(n, bk)], L))
                if x: x["v"] = v; cells.setdefault((rec["set"], f"{rt}/{bk}"), []).append(x)
    info, Dp = HA.pairs(cells)
    for k, I in sorted(info.items()):
        print(f"cell {k}: n {len(I['T'])}, rho {I['rho']:.2f}, gamma {I['gamma']:.3f}, gamma*min {np.median([t['gmin'] for t in I['T']]):.3f}, H-ratio {I['H']:.2f}, best c {I['c']:.2f}")
    mx = max(I["rho"] for I in info.values()); print(f"W1 max cell rho {mx:.2f} ->", "HELD" if mx >= 0.3 else "FAILED")
    s = spearmanr(Dp.rho_mm.replace(np.inf, 1e6), Dp.regret)[0]; sg = spearmanr(Dp.gamma_mm.replace(np.inf, 1e6), Dp.regret)[0]
    d, lo, hi = V18.boot_diff(cells)
    print(f"W2 rho {s:.3f} vs gamma {sg:.3f}; difference {d:+.2f} [{lo:+.2f}, {hi:+.2f}] ->", "HELD" if lo > 0 else "FAILED")
    near = Dp[Dp.rho_mm <= np.log(1.5)]; far = Dp[Dp.rho_mm > np.log(3)]
    gm = [float(np.median([t['gmin'] for t in I['T']])) for I in info.values()]
    print(f"[row] pairs {len(Dp)}, rho {min(I['rho'] for I in info.values()):.2f}-{mx:.2f}, gamma*min {min(gm):.2f}-{max(gm):.2f}, near {np.median(near.regret) if len(near) else np.nan:.3f} ({len(near)}), "
          f"far {np.median(far.regret) if len(far) else np.nan:.3f} ({len(far)}), c vs rho {spearmanr([I['rho'] for I in info.values()], [I['c'] for I in info.values()])[0]:.2f}")
    res = []
    for ty in sorted({k[1] for k in cells}):
        U = [[t] for st in ("cal", "tgt") for t in cells.get((st, ty), [])]; o = V18.run_cell(f"CFLw {ty}", U); res.append(o)
    print(pd.DataFrame(res)[["cell", "guide", "pick", "oracle_c", "E5", "v_guide", "plain_guide"]].round(3).to_string(index=False))
    rng = np.random.default_rng(7); out = []
    for t in [t for v in cells.values() for t in v]:
        v = np.asarray(t["v"]); ix = rng.permutation(len(v)); a, b = v[ix[:15]], v[ix[15:]]
        Ha = float(np.median(a) - t["L"])
        if Ha <= 0 or len(b) < 10: continue
        ma = np.array([a[rng.choice(len(a), 10, replace=False)].min() for _ in range(200)]); g_a = float(np.median((ma - t["L"]) / Ha))
        rho_a = ((t["L"] - t["LB"]) / Ha) / g_a if g_a > 0 else np.inf
        mb = np.array([b[rng.choice(len(b), 10, replace=False)].min() for _ in range(200)])
        est = t["LB"] + CS[:, None] * (mb - t["LB"])[None, :]
        err = np.median(np.abs(np.minimum(np.maximum(est, t["LB"]), mb[None, :]) - t["L"]), 1); cb = float(CS[int(np.argmin(err))])
        if 0 < cb < 1 and np.isfinite(rho_a): out.append((rho_a / (1 + rho_a), cb))
    o = np.array(out); s3 = spearmanr(o[:, 0], o[:, 1])[0]
    print(f"W3 split-half n {len(o)}: Spearman {s3:.3f} ->", "HELD" if s3 >= 0.7 else "FAILED")
