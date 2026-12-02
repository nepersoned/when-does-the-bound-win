"""Analyses requested by the v17 reviews (no new data). Output: results_w8/v18_analysis.log
A1 homogeneity gate inside the 5-instance guide (quartile ratio of per-instance rho on the 5 calibration instances > 2 -> E5)
A2 paired verdicts: better/worse only if the 2.5-97.5% range of (guide - hindsight best) over draws excludes 0
A3 oracle constant weight error per cell
A4 MIPLIB Prop. 1 forecast vs baselines, overall and for 0.25 < rho < 4
A5 MIPLIB per-instance rho on 15 runs vs best weight on the other 15 (non-saturated)
A6 instance-bootstrap interval for Spearman(rho-mismatch) - Spearman(gamma-mismatch)
A7 TSP and hard-JSP rows for the transfer table
  python -I -u v18_analysis.py
"""
import os, json, importlib.util, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(n, f):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
RP = _load("rp", "rho_proxy.py"); GE = _load("ge", "guide_e2e.py"); MA = _load("ma", "miplib_analysis.py"); HA = _load("ha", "homog_analysis.py")
SC = _load("sca", "setcover_analysis.py")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
CS = RP.CS; E5I = GE.E5I; rng = np.random.default_rng(18)


def hr(xs):
    r = np.array([RP.rho(x) for x in xs]); r = r[np.isfinite(r) & (r > 0)]
    if len(r) < 3: return np.inf
    a, b = np.percentile(r, [25, 75]); return b / a if a > 0 else np.inf


def run_cell(name, U, ncal=5, ndraw=200):
    """returns dict with guide, gated guide, pick, oracle c, paired verdicts"""
    weise = isinstance(U, dict)
    if weise:
        keys = list(U); splits = [([x for k2 in keys if k2 != k for x in U[k2]], [U[k]]) for k in keys]
    else:
        if len(U) <= ncal: return None
        splits = []
        for _ in range(ndraw):
            p = rng.permutation(len(U)); splits.append(([x for i in p[:ncal] for x in U[i]], [U[i] for i in p[ncal:]]))
    rows = []
    for cal, te in splits:
        r = GE.one_split(cal, te)
        h = hr(cal); r["H"] = h
        r["gated"] = r["guide 1-3"] if (r["step1"] or h <= 2) else r["E5"]
        r["gate_on"] = float(not r["step1"] and h > 2)
        rows.append(r)
    R = pd.DataFrame(rows); m = R.median(numeric_only=True)
    out = dict(cell=name, guide=m["guide 1-3"], gated=m["gated"], pick=m["oracle pick"], oracle_c=m["oracle c"], E5=m["E5"],
               gate_share=R.gate_on.mean())
    for k in ("guide", "gated"):
        col = "guide 1-3" if k == "guide" else "gated"; d = R[col] - R["oracle pick"]
        lo, hi = np.percentile(d, [2.5, 97.5]); g, p = R[col].median(), R["oracle pick"].median()
        out[f"v_{k}"] = "tie0" if g < 1e-9 and p < 1e-9 else ("better" if hi < 0 else ("worse" if lo > 0 else "indist."))
        out[f"plain_{k}"] = "tie0" if g < 1e-9 and p < 1e-9 else ("better" if g < p - 1e-9 else ("worse" if g > p + 1e-9 else "tied"))
    return out


def test3_cells():
    cells = {}
    for l in open("./data/gap_rho3/runs.jsonl"):
        r = json.loads(l); L = float(r["opt"])
        for hk in ("ls", "ils5000", "port30"):
            v = np.asarray(r[hk], float); H = float(np.median(v) - L)
            bounds = {"lp": float(np.ceil(r["lp"] - 1e-6))}
            for g in (0.25, 0.75, 2.0): bounds[f"g{g}"] = L - g * H if H > 0 else np.nan
            for bk, LB in bounds.items():
                if not np.isfinite(LB): continue
                x = RP.inst(v, f"r3_{r['name']}_{hk}_{bk}", L, LB)
                if x: x["tid"] = x["tid"]; cells.setdefault((r["set"], f"{bk}/{hk}"), []).append(x)
    return cells


def boot_diff(cells, B=200):
    """instance bootstrap within each cell; returns (diff, lo, hi) of Spearman rho-mm minus gamma-mm"""
    keys = list(cells); arrs = {k: cells[k] for k in keys}
    def stat(sample):
        info = {k: HA.cellinfo(v) for k, v in sample.items() if len(v) >= 4}
        rows = []
        for kc in [k for k in info if k[0] == "cal"]:
            for kt in [k for k in info if k[0] == "tgt"]:
                C, T = info[kc], info[kt]; ci = int(np.argmin(np.abs(CS - C["c"]))); ti = int(np.argmin(np.abs(CS - T["c"])))
                reg = float(np.median([t["blend"][ci] for t in T["T"]]) - np.median([t["blend"][ti] for t in T["T"]]))
                rc, rt, gc, gt = C["rho"], T["rho"], C["gamma"], T["gamma"]
                mm = abs(np.log(rt / rc)) if (np.isfinite(rc) and np.isfinite(rt) and rc > 0 and rt > 0) else (0.0 if rc == rt else 1e6)
                gm = abs(np.log(gt / gc)) if gc > 0 and gt > 0 else (0.0 if gc == gt else 1e6)
                rows.append((mm, gm, reg))
        a = np.array(rows); return spearmanr(a[:, 0], a[:, 2])[0] - spearmanr(a[:, 1], a[:, 2])[0]
    base = stat(arrs); bs = []
    for _ in range(B):
        smp = {k: [v[i] for i in rng.integers(0, len(v), len(v))] for k, v in arrs.items()}
        try: bs.append(stat(smp))
        except Exception: pass
    lo, hi = np.percentile(bs, [2.5, 97.5]); return base, lo, hi


if __name__ == "__main__":
    # ---------------- A1-A3 over all real-bound cells ----------------
    res = []
    for name, U in GE.classes():
        o = run_cell(name, U, 3 if isinstance(U, dict) else 5); o["set"] = "original"; res.append(o)
    for name, U in GE.fresh_cells():
        o = run_cell(name, U); o["set"] = "fresh GAP" + (" (synthetic)" if "/g" in name or " g" in name else ""); res.append(o)
    SC.D = "./data/gaphighs"; gh = SC.build()
    for ty in sorted({k[1] for k in gh}):
        U = [[t] for s in ("cal", "tgt") for t in gh.get((s, ty), [])]; o = run_cell(f"GAP HiGHS {ty}", U); o["set"] = "GAP HiGHS"; res.append(o)
    mc, _, _ = MA.build()
    for bk in ("lp", "dual5", "dual30"):
        for rt in ("T1", "T5"):
            U = [[t] for s in ("cal", "tgt") for t in mc.get((s, bk, rt), [])]; o = run_cell(f"MIPLIB {rt}/{bk}", U); o["set"] = "MIPLIB"; res.append(o)
    G = pd.DataFrame(res); pd.set_option("display.width", 250)
    print(G.round(3).to_string(index=False)); G.to_csv(os.path.join(HERE, "results_w8", "v18_guide_cells.csv"), index=False)
    for st in G.set.unique():
        g = G[G.set == st]
        print(f"[A1/A2] {st}: n {len(g)} | plain guide {g.plain_guide.value_counts().to_dict()} | paired guide {g.v_guide.value_counts().to_dict()} | "
              f"plain gated {g.plain_gated.value_counts().to_dict()} | paired gated {g.v_gated.value_counts().to_dict()} | gate fired median {g.gate_share.median():.2f}")
    print(f"[A3] median (guide - oracle c) over all cells: {np.median(G.guide - G.oracle_c):.3f}; over fresh GAP real: {np.median((G.guide - G.oracle_c)[G.set == 'fresh GAP']):.3f}")
    # ---------------- A4 Prop. 1 forecast baselines on MIPLIB ----------------
    pk = 1 - 2 ** (-1 / 10); xs = [t for v in mc.values() for t in v]; recs = []
    for t in xs:
        v = np.asarray(t["v"]); idx = rng.permutation(len(v)); a, b = v[idx[:15]], v[idx[15:]]
        if len(b) < 10: continue
        mins = np.array([b[rng.choice(len(b), 10, replace=False)].min() for _ in range(200)])
        truth = t["gamma"] < float(np.median((mins - t["L"]) / t["H"]))
        q = (np.quantile(a, pk, method="inverted_cdf") - t["L"]) / t["H"]
        recs.append(dict(truth=truth, prop1=(t["gamma"] < q), min15=(t["gamma"] < (a.min() - t["L"]) / t["H"]),
                         med15=(t["gamma"] < (np.median(a) - t["L"]) / t["H"]), btype=("dual" in t["tid"].split("_")[-1]), rho=RP.rho(t)))
    P = pd.DataFrame(recs); hard = P[(P.rho > 0.25) & (P.rho < 4)]
    for col in ("prop1", "min15", "med15", "btype"):
        print(f"[A4] forecast {col}: all {np.mean(P[col] == P.truth):.3f} (n {len(P)}), 0.25<rho<4 {np.mean(hard[col] == hard.truth):.3f} (n {len(hard)})")
    print(f"[A4] base rate bound wins {P.truth.mean():.3f}; in hard subset {hard.truth.mean():.3f}")
    # ---------------- A5 split-half rho vs best weight ----------------
    out5 = []
    for t in xs:
        v = np.asarray(t["v"]); idx = rng.permutation(len(v)); a, b = v[idx[:15]], v[idx[15:]]
        if len(b) < 10: continue
        Ha = float(np.median(a) - t["L"]); Hb = float(np.median(b) - t["L"])
        if Ha <= 0 or Hb <= 0: continue
        ma = np.array([a[rng.choice(len(a), 10, replace=False)].min() for _ in range(200)]); g_a = float(np.median((ma - t["L"]) / Ha))
        rho_a = ((t["L"] - t["LB"]) / Ha) / g_a if g_a > 0 else np.inf
        mb = np.array([b[rng.choice(len(b), 10, replace=False)].min() for _ in range(200)])
        est = t["LB"] + CS[:, None] * (mb - t["LB"])[None, :]
        err = np.median(np.abs(np.minimum(np.maximum(est, t["LB"]), mb[None, :]) - t["L"]), 1); cb = float(CS[int(np.argmin(err))])
        if 0 < cb < 1 and np.isfinite(rho_a): out5.append((rho_a / (1 + rho_a), cb))
    o5 = np.array(out5)
    print(f"[A5] MIPLIB split-half, non-saturated n {len(o5)}: Spearman {spearmanr(o5[:, 0], o5[:, 1])[0]:.3f}, median |diff| {np.median(np.abs(o5[:, 0] - o5[:, 1])):.3f}")
    # ---------------- A6 bootstrap on rho-vs-gamma ----------------
    sets = {"test 3": test3_cells(), "test 4 (GAP HiGHS)": gh, "test 5 (MIPLIB)": {(k[0], f"{k[2]}/{k[1]}"): v for k, v in mc.items()}}
    c = {}
    for runs, bounds in (("2opt", ("weak", "hk")), ("ils", ("hk",))):
        for b in bounds:
            sm, lg = RP.tsp(b, runs); x, y = HA.halves(lg); c[("cal", f"{runs}/{b}")] = x; c[("tgt", f"{runs}/{b}")] = y
    sets["TSP"] = c; c = {}
    for b in ("weak", "strong", "cpsat10"):
        x, y = HA.halves(RP.jsp_hard(b)); c[("cal", f"ls/{b}")] = x; c[("tgt", f"ls/{b}")] = y
    x, y = HA.halves(RP.jsp_hard("strong", "cpsat")); c[("cal", "cpsat/strong")] = x; c[("tgt", "cpsat/strong")] = y
    sets["hard JSP"] = c
    for nm, cs in sets.items():
        d, lo, hi = boot_diff(cs); print(f"[A6] {nm}: Spearman(rho) - Spearman(gamma) = {d:+.2f}, 95% instance bootstrap [{lo:+.2f}, {hi:+.2f}]", flush=True)
    # ---------------- A7 table rows ----------------
    for nm in ("TSP", "hard JSP"):
        info, Dp = HA.pairs(sets[nm]); g = Dp
        near = g[g.rho_mm <= np.log(1.5)]; far = g[g.rho_mm > np.log(3)]
        gm = [float(np.median([t["gmin"] for t in I["T"]])) for I in info.values()]
        print(f"[A7] {nm}: pairs {len(g)}, rho {min(I['rho'] for I in info.values()):.2f}-{max(I['rho'] for I in info.values()):.2f}, gamma*min {min(gm):.2f}-{max(gm):.2f}, "
              f"Spearman rho {spearmanr(g.rho_mm.replace(np.inf, 1e6), g.regret)[0]:.2f} gamma {spearmanr(g.gamma_mm.replace(np.inf, 1e6), g.regret)[0]:.2f}, "
              f"near {np.median(near.regret) if len(near) else np.nan:.3f} ({len(near)}), far {np.median(far.regret) if len(far) else np.nan:.3f} ({len(far)}), "
              f"c vs rho {spearmanr([I['rho'] for I in info.values()], [I['c'] for I in info.values()])[0]:.2f}")
