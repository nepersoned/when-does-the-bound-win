"""Homogeneity (H-ratio of per-instance rho on the calibration half) vs rho-transfer and the guide.
Output: results_w8/homog.log / homog_pairs.csv.   python -I -u homog_analysis.py
"""
import os, json, importlib.util, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(n, f):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
RP = _load("rp", "rho_proxy.py"); MA = _load("ma", "miplib_analysis.py"); GE = _load("ge", "guide_e2e.py")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
CS = RP.CS


def hratio(T):
    r = np.array([RP.rho(t) for t in T]); r = r[np.isfinite(r) & (r > 0)]
    if len(r) < 4: return np.nan
    a, b = np.percentile(r, [25, 75]); return float(b / a) if a > 0 else np.inf


def halves(xs):
    xs = sorted([x for x in xs if x], key=lambda x: x["tid"])
    return xs[0::2], xs[1::2]


def cellinfo(T):
    B = np.median(np.stack([t["blend"] for t in T]), 0); ci = int(np.argmin(B))
    return dict(T=T, c=float(CS[ci]), rho=float(np.median([RP.rho(t) for t in T])), gamma=float(np.median([t["gamma"] for t in T])), H=hratio(T))


def pairs(cells):
    """cells: {(set, label): [inst]}  -> DataFrame of cal x tgt pairs"""
    info = {k: cellinfo(v) for k, v in cells.items() if len(v) >= 4}
    rows = []
    for kc in [k for k in info if k[0] == "cal"]:
        for kt in [k for k in info if k[0] == "tgt"]:
            C, T = info[kc], info[kt]; cidx = int(np.argmin(np.abs(CS - C["c"]))); tidx = int(np.argmin(np.abs(CS - T["c"])))
            et = float(np.median([t["blend"][cidx] for t in T["T"]])); eb = float(np.median([t["blend"][tidx] for t in T["T"]]))
            rc, rt = C["rho"], T["rho"]
            mm = abs(np.log(rt / rc)) if (np.isfinite(rc) and np.isfinite(rt) and rc > 0 and rt > 0) else (0.0 if rc == rt else np.inf)
            gc, gt = C["gamma"], T["gamma"]; gm = abs(np.log(gt / gc)) if gc > 0 and gt > 0 else (0.0 if gc == gt else np.inf)
            rows.append(dict(cal=kc[1], tgt=kt[1], rho_cal=rc, rho_tgt=rt, H_cal=C["H"], rho_mm=mm, gamma_mm=gm, regret=et - eb))
    return info, pd.DataFrame(rows)


def report(name, cells, out):
    info, Dp = pairs(cells)
    for k, I in sorted(info.items()): print(f"  {name} cell {k}: n {len(I['T'])}, rho {I['rho']:.2f}, H-ratio {I['H']:.1f}, best c {I['c']:.2f}")
    if Dp.empty: print(f"  {name}: no pairs"); return None
    s = spearmanr(Dp.rho_mm.replace(np.inf, 1e6), Dp.regret)[0]; sg = spearmanr(Dp.gamma_mm.replace(np.inf, 1e6), Dp.regret)[0]
    calH = [I["H"] for k, I in info.items() if k[0] == "cal"]; hom = [h <= 2 for h in calH if np.isfinite(h)]
    status = "homogeneous" if hom and all(hom) else ("heterogeneous" if sum(not h for h in hom) > len(hom) / 2 else "mixed")
    print(f"{name}: {len(Dp)} pairs, calibration H-ratios {[round(h, 1) for h in calH]} -> {status}; Spearman rho {s:.2f}, gamma {sg:.2f}")
    Dp["set"] = name; out.append(Dp)
    return dict(name=name, status=status, spearman=s, spearman_gamma=sg, pairs=len(Dp))


if __name__ == "__main__":
    out = []; summ = []
    # (a) TSP large
    cells = {}
    for runs, bounds in (("2opt", ("weak", "hk")), ("ils", ("hk",))):
        for b in bounds:
            sm, lg = RP.tsp(b, runs); c, t = halves(lg)
            cells[("cal", f"{runs}/{b}")] = c; cells[("tgt", f"{runs}/{b}")] = t
    summ.append(report("TSP", cells, out))
    # (b) hard JSP
    cells = {}
    for b in ("weak", "strong", "cpsat10"):
        c, t = halves(RP.jsp_hard(b)); cells[("cal", f"ls/{b}")] = c; cells[("tgt", f"ls/{b}")] = t
    c, t = halves(RP.jsp_hard("strong", "cpsat")); cells[("cal", "cpsat/strong")] = c; cells[("tgt", "cpsat/strong")] = t
    summ.append(report("hard JSP", cells, out))
    # (c') type-D GAP with HiGHS incumbents (amendment)
    gh = "./data/gaphighs"
    if os.path.exists(gh + "/runs.jsonl"):
        SC = _load("sca", "setcover_analysis.py"); SC.D = gh; cells = SC.build()
        summ.append(report("GAP, HiGHS runs", cells, out))
    # (d) MIPLIB
    mc, drop, names = MA.build()
    cells = {(k[0], f"{k[2]}/{k[1]}"): v for k, v in mc.items()}
    summ.append(report("MIPLIB", cells, out))
    S = pd.DataFrame([s for s in summ if s]); print("\n", S.to_string(index=False))
    hom = S[S.status == "homogeneous"]; het = S[S.status == "heterogeneous"]
    ok1 = (hom.spearman >= 0.5).all() and (het.spearman < 0.5).all()
    print("H1 ->", "HELD" if ok1 else "FAILED", "(mixed sets are not scored)")
    pd.concat(out).to_csv(os.path.join(HERE, "results_w8", "homog_pairs.csv"), index=False)
    # H3: MIPLIB per-instance best weight vs rho/(1+rho)
    xs = [t for v in mc.values() for t in v]; cb = [float(CS[int(np.argmin(t["blend"]))]) for t in xs]
    r = np.array([RP.rho(t) for t in xs]); pr = np.where(np.isfinite(r), r / (1 + r), 1.0)
    s3 = spearmanr(cb, pr)[0]; mad = float(np.median(np.abs(np.array(cb) - pr)))
    print(f"H3 MIPLIB per-instance best c vs rho/(1+rho): Spearman {s3:.3f} (>= 0.7), median |diff| {mad:.3f} over {len(xs)} ->", "HELD" if s3 >= 0.7 else "FAILED")
    # descriptive: Prop. 1 forecast from 15 seeds, scored on draws from the other 15
    pk = 1 - 2 ** (-1 / 10); rng = np.random.default_rng(5); ag = []; base = []
    for t in xs:
        v = np.asarray(t["v"]); idx = rng.permutation(len(v)); a, b = v[idx[:15]], v[idx[15:]]
        if len(b) < 10: continue
        q = (np.quantile(a, pk, method="inverted_cdf") - t["L"]) / t["H"]
        mins = np.array([b[rng.choice(len(b), 10, replace=False)].min() for _ in range(200)])
        g2 = float(np.median((mins - t["L"]) / t["H"]))
        beats = t["gamma"] < g2; ag.append(beats == (t["gamma"] < q)); base.append(beats)
    print(f"[descr] Prop. 1 split-half on MIPLIB: agreement {np.mean(ag):.3f} on {len(ag)} task-bound pairs; base rate 'bound beats min' {np.mean(base):.3f}")

    # H2: guide (5 solved instances) per cell type over both halves; homogeneity = calibration-half H-ratio <= 2
    GE.G2MODE = False; rows = []
    def guide_cells(name, cells):
        types = sorted({k[1] for k in cells})
        for ty in types:
            cal = cells.get(("cal", ty), []); tgt = cells.get(("tgt", ty), [])
            U = [[t] for t in cal + tgt]
            if len(U) < 8: continue
            m, R = GE.evaluate(f"{name} {ty}", U, 5)
            rows.append(dict(set=name, cell=ty, H=hratio(cal), homog=hratio(cal) <= 2, verdict=m["verdict"], guide=m["guide 1-3"], pick=m["oracle pick"]))
    cellsets = {}
    c = {}
    for runs, bounds in (("2opt", ("weak", "hk")), ("ils", ("hk",))):
        for b in bounds:
            sm, lg = RP.tsp(b, runs); x, y = halves(lg); c[("cal", f"{runs}/{b}")] = x; c[("tgt", f"{runs}/{b}")] = y
    cellsets["TSP"] = c; c = {}
    for b in ("weak", "strong", "cpsat10"):
        x, y = halves(RP.jsp_hard(b)); c[("cal", f"ls/{b}")] = x; c[("tgt", f"ls/{b}")] = y
    x, y = halves(RP.jsp_hard("strong", "cpsat")); c[("cal", "cpsat/strong")] = x; c[("tgt", "cpsat/strong")] = y
    cellsets["hard JSP"] = c
    if os.path.exists(gh + "/runs.jsonl"): cellsets["GAP, HiGHS runs"] = SC.build()
    cellsets["MIPLIB"] = {(k[0], f"{k[2]}/{k[1]}"): v for k, v in mc.items()}
    for nm, cs in cellsets.items(): guide_cells(nm, cs)
    G = pd.DataFrame(rows); print("\n", G.round(3).to_string(index=False))
    wh = (G[G.homog].verdict == "better").mean() if G.homog.any() else np.nan
    wn = (G[~G.homog].verdict == "better").mean() if (~G.homog).any() else np.nan
    print(f"H2 guide better-than-pick share: homogeneous {wh:.2f} ({G.homog.sum()} cells) vs heterogeneous {wn:.2f} ({(~G.homog).sum()} cells) ->",
          "HELD" if (np.isfinite(wh) and np.isfinite(wn) and wh > wn) else "FAILED/untestable")
