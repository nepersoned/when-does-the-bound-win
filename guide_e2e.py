"""End-to-end test of the practical guide (Sect. 6) as a procedure (reviewer request after v12; post hoc).
For each class and real bound: draw n_cal solved units at random (instances; Weise: whole instances), apply the guide
using only them, and evaluate on the remaining units (k = 10, median error / H; 200 random splits; Weise: the four
leave-one-instance-out folds):
  step 1: bound exact on more than half of the calibration instances -> report the bound;
  else  guide(1-3): blend with c chosen on the calibration instances; guide(1-2): E5 (step 1 still uses them).
  guide+E8 (variant suggested by v14 reviewers): in step 2, choose between the calibrated blend and E8 on the calibration set.
Compared with bound, minimum, E5, E8 and the hindsight pick (best of bound, min, E5, E8 on the test units of each split).
Verdict: better (guide < pick by more than 1e-9), tied, worse. Also per-split shares: guide better than the pick,
than E5 alone, than the bound alone; 10/90% quantiles of (guide - pick) over splits.
v14 version (ties at nonzero error counted as better) kept as results_w8/guide_e2e_v14.py.bak.
  python -I -u guide_e2e.py
"""
import os, sys, json, importlib.util, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
s_ = importlib.util.spec_from_file_location("rp", os.path.join(HERE, "rho_proxy.py")); RP = importlib.util.module_from_spec(s_); s_.loader.exec_module(RP)
import numpy as np, pandas as pd

DATA = RP.DATA; rng = np.random.default_rng(11); CS = RP.CS; E5I = int(np.argmin(np.abs(CS - 0.588)))
EPS = 1e-9


def units_simple(xs): return [[x] for x in xs if x]


def classes():
    sm = pd.read_csv(os.path.join(DATA, "index_factory_lp.csv")); cps = pd.read_csv(os.path.join(HERE, "results_w5", "cpsat.csv")).set_index("task_id")
    for fam in ("jsp", "rcpsp"):
        rows = sm[sm.family == fam]
        for b in ("weak", "strong", "cpsat10"):
            xs = []
            for t in rows.itertuples():
                v = np.load(os.path.join(DATA, "factory_tasks", t.task_id + ".npy")).astype(float)
                LB = {"weak": t.lb, "strong": t.lb_strong, "cpsat10": cps.loc[t.task_id, "cp10_lb"] if t.task_id in cps.index else np.nan}[b]
                if not np.isfinite(LB): continue
                xs.append(RP.inst(v, t.task_id + b, float(t.opt), float(LB)))
            yield f"{fam.upper()} small / {b}", units_simple(xs)
    for b in ("weak", "strong", "cpsat10"):
        yield f"JSP hard ILS / {b}", units_simple(RP.jsp_hard(b))
    yield "JSP hard CP-SAT runs / strong", units_simple(RP.jsp_hard("strong", "cpsat"))
    for runs in ("2opt", "ils"):
        for b in (("weak", "hk") if runs == "2opt" else ("hk",)):
            sm_, lg = RP.tsp(b, runs); yield f"TSP {runs} large / {b}", units_simple(lg)
    for b in ("lp", "dual10"):
        G = RP.gap(b); yield f"GAP large / {b}", units_simple(G["large"])
    w = pd.read_csv(os.path.join(DATA, "index_weise.csv")); w = w[w.opt.notna()]
    for b in ("weak", "strong"):
        U = {}
        for t in w.itertuples():
            v = np.load(os.path.join(DATA, "weise_tasks", t.task_id + ".npy")).astype(float)
            x = RP.inst(v, t.task_id + b, float(t.opt), float(t.lb if b == "weak" else t.lb_strong))
            if x: U.setdefault(t.inst, []).append(x)
        yield f"Weise / {b}", U


def unit_err(u, f):
    """median over a unit's tasks of f(task)."""
    return float(np.median([f(x) for x in u]))


def g2_choice(calU):
    """leave-one-instance-out choice among calibrated blend, E5, E8, bound (tie order as listed)."""
    errs = {"calibrated": [], "E5": [], "E8": [], "bound": []}
    for i, u in enumerate(calU):
        rest = [x for j, v in enumerate(calU) if j != i for x in v]
        ci = int(np.argmin(np.median(np.stack([x["blend"] for x in rest]), 0)))
        errs["calibrated"].append(unit_err(u, lambda x: x["blend"][ci])); errs["E5"].append(unit_err(u, lambda x: x["blend"][E5I]))
        errs["E8"].append(unit_err(u, lambda x: x["E8err"])); errs["bound"].append(unit_err(u, lambda x: x["gamma"]))
    med = {k: float(np.median(v)) for k, v in errs.items()}
    best = min(med.values())
    for k in ("calibrated", "E5", "E8", "bound"):
        if med[k] <= best + 1e-12: return k


def one_split(cal, te, calU=None):
    exact = np.mean([x["gamma"] <= 1e-12 for x in cal]) > 0.5
    ci = int(np.argmin(np.median(np.stack([x["blend"] for x in cal]), 0)))
    use_e8 = float(np.median([x["E8err"] for x in cal])) < float(np.median([x["blend"][ci] for x in cal]))
    f = {"bound": lambda x: x["gamma"], "min": lambda x: x["gmin"], "E5": lambda x: x["blend"][E5I], "E8": lambda x: x["E8err"],
         "calibrated": lambda x: x["blend"][ci]}
    r = {k: float(np.median([unit_err(u, fn) for u in te])) for k, fn in f.items()}
    r["guide 1-2"] = r["bound"] if exact else r["E5"]
    r["guide 1-3"] = r["bound"] if exact else r["calibrated"]
    r["guide+E8"] = r["bound"] if exact else (r["E8"] if use_e8 else r["calibrated"])
    r["oracle pick"] = min(r["bound"], r["E5"], r["E8"], r["min"])
    r["oracle c"] = float(np.min(np.median(np.stack([np.median(np.stack([x["blend"] for x in u]), 0) for u in te]), 0)))
    r["step1"] = float(exact); r["c"] = float(CS[ci]); r["useE8"] = float(use_e8)
    if calU is not None:
        ch = "bound" if exact else g2_choice(calU)
        r["G2"] = r[ch]; r["G2pick"] = ch
    return r


def evaluate(name, U, ncal):
    if isinstance(U, dict):   # Weise: leave-one-instance-out folds
        keys = list(U); splits = [([x for k2 in keys if k2 != k for x in U[k2]], [U[k]], k, [U[k2] for k2 in keys if k2 != k]) for k in keys]; n = len(keys)
    else:
        n = len(U)
        if n <= ncal: return None, None
        splits = []
        for _ in range(200):
            p = rng.permutation(n); splits.append(([x for i in p[:ncal] for x in U[i]], [U[i] for i in p[ncal:]], None, [U[i] for i in p[:ncal]]))
    out = []
    for cal, te, k, calU in splits:
        r = one_split(cal, te, calU if G2MODE else None); r["fold"] = k; out.append(r)
    R = pd.DataFrame(out)
    num = R.drop(columns=["fold"] + (["G2pick"] if "G2pick" in R else []))
    m = num.median()
    d = R["guide 1-3"] - R["oracle pick"]
    m["share<pick"] = float((d < -EPS).mean()); m["share>pick"] = float((d > EPS).mean())
    m["share<E5"] = float((R["guide 1-3"] < R["E5"] - EPS).mean()); m["share>E5"] = float((R["guide 1-3"] > R["E5"] + EPS).mean())
    m["share<bound"] = float((R["guide 1-3"] < R["bound"] - EPS).mean()); m["share>bound"] = float((R["guide 1-3"] > R["bound"] + EPS).mean())
    m["d10"] = float(d.quantile(0.1)); m["d90"] = float(d.quantile(0.9))
    m["step1 share"] = R.step1.mean(); m["useE8 share"] = R.useE8.mean(); m["class"] = name; m["ncal"] = ncal if not isinstance(U, dict) else 3; m["units"] = n
    g, p = m["guide 1-3"], m["oracle pick"]
    m["verdict"] = "tie0" if g < EPS and p < EPS else ("tied" if abs(g - p) <= EPS else ("better" if g < p else "worse"))
    gp = m["guide+E8"]
    m["verdict+E8"] = "tie0" if gp < EPS and p < EPS else ("tied" if abs(gp - p) <= EPS else ("better" if gp < p else "worse"))
    if "G2" in R:
        g2 = m["G2"]; m["verdictG2"] = "tie0" if g2 < EPS and p < EPS else ("tied" if abs(g2 - p) <= EPS else ("better" if g2 < p else "worse"))
        m["G2picks"] = R.G2pick.value_counts(normalize=True).round(2).to_dict()
    return m, R


def fresh_cells():
    """target cells of the rho tests 2 and 3."""
    LOC = "./data"
    for l in []: pass
    cells = {}
    for l in open(LOC + "/gap_rho2/runs.jsonl"):
        r = json.loads(l)
        if r["set"] != "tgt": continue
        for bk in ("lp", "dual1", "dual10"):
            LB = float(np.ceil(r[bk] - 1e-6))
            for hk in ("ls", "ils"):
                x = RP.inst(r[hk], f"r2_{r['name']}_{hk}", float(r["opt"]), LB)
                if x: cells.setdefault(f"test2 {bk}/{hk}", []).append([x])
    for l in open(LOC + "/gap_rho3/runs.jsonl"):
        r = json.loads(l)
        if r["set"] != "tgt": continue
        L = float(r["opt"])
        for hk in ("ls", "ils5000", "port30"):
            v = np.asarray(r[hk], float); H = float(np.median(v) - L)
            bounds = {"lp": float(np.ceil(r["lp"] - 1e-6))}
            for g in (0.25, 0.75, 2.0): bounds[f"g{g}"] = L - g * H if H > 0 else np.nan
            for bk, LB in bounds.items():
                if not np.isfinite(LB): continue
                x = RP.inst(v, f"r3_{r['name']}_{hk}_{bk}", L, LB)
                if x: cells.setdefault(f"test3 {bk}/{hk}", []).append([x])
    for k, U in cells.items(): yield k, U


G2MODE = len(sys.argv) > 1 and sys.argv[1] == "g2"


def run_g2():
    rows = []
    for tag, gen in (("a", classes()), ("b", fresh_cells())):
        for name, U in gen:
            for ncal in ((3,) if isinstance(U, dict) else (3, 5)):
                m, R = evaluate(name, U, ncal)
                if m is None: continue
                m["set"] = tag; rows.append(m)
                print(f"[{tag}] {name:32s} ncal {int(m['ncal'])} | bound {m['bound']:.3f} E5 {m['E5']:.3f} E8 {m['E8']:.3f} min {m['min']:.3f} | old {m['guide 1-3']:.3f} G2 {m['G2']:.3f} "
                      f"picks {m['G2picks']} | pick {m['oracle pick']:.3f} | old {m['verdict']} G2 {m['verdictG2']}", flush=True)
    D = pd.DataFrame(rows); D.to_csv(os.path.join(HERE, "results_w8", "guide_g2.csv"), index=False)
    for tag in ("a", "b"):
        for nc in (3, 5):
            g = D[(D.set == tag) & ((D.ncal == nc) | D["class"].str.startswith("Weise"))].drop_duplicates("class", keep="last")
            print(f"set {tag} ncal {nc}: pairs {len(g)} old {g.verdict.value_counts().to_dict()} G2 {g.verdictG2.value_counts().to_dict()} "
                  f"| G2 - old: median {np.median(g['G2'] - g['guide 1-3']):+.3f}, max {np.max(g['G2'] - g['guide 1-3']):+.3f}, G2<old on {(g['G2'] < g['guide 1-3'] - EPS).sum()}")
    b5 = D[(D.set == "b") & (D.ncal == 5)]; a5 = D[(D.set == "a") & ((D.ncal == 5) | D["class"].str.startswith("Weise"))].drop_duplicates("class", keep="last")
    w1 = (b5.verdictG2 == "worse").sum(); print(f"P1 (b, ncal 5): G2 worse than pick on {w1} of {len(b5)} (<= 6) ->", "HELD" if w1 <= 6 else "FAILED")
    dd = b5["G2"] - b5["guide 1-3"]; ok2 = (dd <= 0.02 + 1e-12).all() and (dd < -EPS).any()
    print(f"P2 (b, ncal 5): max G2-old {dd.max():+.3f}, cells with G2 < old {(dd < -EPS).sum()} ->", "HELD" if ok2 else "FAILED")
    w3 = (a5.verdictG2 == "worse").sum(); print(f"P3 (a, ncal 5): G2 worse on {w3} of {len(a5)} (<= 5) ->", "HELD" if w3 <= 5 else "FAILED")


if __name__ == "__main__" and G2MODE:
    run_g2()
elif __name__ == "__main__":
    rows = []
    for name, U in classes():
        for ncal in ((3,) if isinstance(U, dict) else (3, 5)):
            m, R = evaluate(name, U, ncal)
            if m is None: continue
            rows.append(m)
            print(f"{name:32s} ncal {int(m['ncal'])} units {int(m['units']):3d} | step1 {m['step1 share']:.2f} c {m['c']:.2f} | bound {m['bound']:.3f} min {m['min']:.3f} "
                  f"E5 {m['E5']:.3f} E8 {m['E8']:.3f} | guide1-2 {m['guide 1-2']:.3f} guide1-3 {m['guide 1-3']:.3f} guide+E8 {m['guide+E8']:.3f} (E8 chosen {m['useE8 share']:.2f}) | "
                  f"pick {m['oracle pick']:.3f} oracle c {m['oracle c']:.3f} | {m['verdict']} / +E8 {m['verdict+E8']} | "
                  f"splits guide<pick {m['share<pick']:.2f} >pick {m['share>pick']:.2f}; <E5 {m['share<E5']:.2f} >E5 {m['share>E5']:.2f}; <bound {m['share<bound']:.2f} >bound {m['share>bound']:.2f}; "
                  f"guide-pick q10 {m['d10']:+.3f} q90 {m['d90']:+.3f}", flush=True)
            if isinstance(U, dict):
                for _, r in R.iterrows():
                    print(f"    Weise fold test {r['fold']}: step1 {bool(r['step1'])} c {r['c']:.2f} | guide {r['guide 1-3']:.3f} guide+E8 {r['guide+E8']:.3f} | "
                          f"bound {r['bound']:.3f} min {r['min']:.3f} E5 {r['E5']:.3f} E8 {r['E8']:.3f} | pick {r['oracle pick']:.3f}", flush=True)
    D = pd.DataFrame(rows); D.to_csv(os.path.join(HERE, "results_w8", "guide_e2e.csv"), index=False)
    for nc in (3, 5):
        g = D[(D.ncal == nc) | (D["class"].str.startswith("Weise"))] if nc == 5 else D[D.ncal == 3]
        g = g.drop_duplicates("class", keep="last")
        print(f"ncal {nc} (Weise: 3, LOO): pairs {len(g)} guide {g.verdict.value_counts().to_dict()} | guide+E8 {g['verdict+E8'].value_counts().to_dict()}")
        e5 = (g["guide 1-3"] < g["E5"] - EPS).sum(), (g["guide 1-3"] > g["E5"] + EPS).sum()
        bd = (g["guide 1-3"] < g["bound"] - EPS).sum(), (g["guide 1-3"] > g["bound"] + EPS).sum()
        print(f"   guide vs always-E5: better {e5[0]} worse {e5[1]} | vs bound alone: better {bd[0]} worse {bd[1]}")
