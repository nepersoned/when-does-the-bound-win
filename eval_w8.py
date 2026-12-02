"""W8 analysis, CP-SAT incumbents as runs on NEW closed job shops (results_w8/), weight c
transferred from the W7 set of 32 (results_w7/), signals S1 (LB <= machine-load bound) and S2 (n/m >= 2).
Errors in % of the optimum. Gain = bound error - estimator error (positive = estimator better).
  python -I eval_w8.py
"""
import os, json, zlib, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("fg", os.path.join(HERE, "factory_gen.py")); FG = importlib.util.module_from_spec(_s); _s.loader.exec_module(FG)
import numpy as np, pandas as pd

LOC = "./data"
CS = np.round(np.linspace(0, 1, 101), 3); REPS = 200; rng = np.random.default_rng(88)


def load(dirname, optfile, resfile):
    opt = json.load(open(optfile)); out = []
    for l in open(resfile):
        r = json.loads(l); inst = FG.read_jsp(f"{LOC}/{dirname}/{r['instance']}.json")
        out.append(dict(name=r["instance"], L=float(opt[r["instance"]]), v=np.array(r["values"], float), b=np.array(r["bounds"], float),
                        ml=FG.jsp_lb(inst), nm=len(inst["jobs"]) / inst["M"]))
    return out


def per_k(recs, k):
    rows = []
    for r in recs:
        rr = np.random.default_rng(zlib.crc32(r["name"].encode()) + k)
        idx = np.argsort(rr.random((REPS, len(r["v"]))), 1)[:, :k]
        m = r["v"][idx].min(1); LB = np.ceil(r["b"][idx].max(1) - 1e-6); L = r["L"]
        e = lambda x: float(np.median(np.abs(x - L) / L * 100))
        rows.append(dict(name=r["name"], exact=bool(np.median(LB) >= L), S1=bool(np.median(LB) <= r["ml"]), S2=r["nm"] >= 2,
                         bound=e(LB), inc=e(m), blend=np.array([e(LB + c * (m - LB)) for c in CS]),
                         solver_gap=float(np.median((m - LB) / m * 100)), true_gap=float(np.median((m - L) / m * 100))))
    return rows


def ci(x, f):
    x = np.asarray(x); i = rng.integers(0, len(x), (5000, len(x))); return np.percentile(f(x[i], axis=1), [2.5, 97.5])


w7 = load("jsp_hard", LOC + "/jsp_hard_optima.json", os.path.join(HERE, "results_w7", "cpsat_runs.jsonl"))
w8 = load("jsp_hard2", LOC + "/jsp_hard2_optima.json", os.path.join(HERE, "results_w8", "cpsat_runs.jsonl"))
print("W8 instances:", len(w8))
summ, per_inst = [], []
for k in (1, 5, 10):
    a7 = per_k(w7, k); ci_ = int(np.argmin(np.median(np.stack([x["blend"] for x in a7]), 0))); c = CS[ci_]
    a8 = per_k(w8, k)
    for x in a8:
        x["blendc"] = x["blend"][ci_]
        x["S1rule"] = x["bound"] if x["S1"] else x["blendc"]
        x["S2rule"] = x["bound"] if x["S2"] else x["blendc"]
    d = pd.DataFrame([{kk: vv for kk, vv in x.items() if kk != "blend"} for x in a8]); d["k"] = k
    per_inst.append(d)
    ex = d.exact.values
    for sig in ("S1", "S2"):
        fl = d[sig].values
        prec = float(np.mean(ex[fl])) if fl.any() else np.nan; rec = float(np.mean(fl[ex])) if ex.any() else np.nan
        summ.append(dict(k=k, what=f"signal {sig}", value=f"flags {fl.sum()}, precision {prec:.2f}, recall {rec:.2f}"))
    for est in ("inc", "blendc", "S1rule", "S2rule"):
        g = d.bound.values - d[est].values
        lo_m, hi_m = ci(g, np.mean); lo_d, hi_d = ci(g, np.median)
        summ.append(dict(k=k, what=est, value=f"median err {d[est].median():.2f} (bound {d.bound.median():.2f}); mean gain {g.mean():+.2f} [{lo_m:+.2f},{hi_m:+.2f}]; "
                                           f"median gain {np.median(g):+.2f} [{lo_d:+.2f},{hi_d:+.2f}]; better on {np.mean(g > 0.05):.2f}, worse on {np.mean(g < -0.05):.2f}"))
    for grp, gg in d.groupby("exact"):
        summ.append(dict(k=k, what=f"exact={grp} (n={len(gg)})", value=f"bound {gg.bound.median():.2f}, inc {gg.inc.median():.2f}, blend {gg.blendc.median():.2f}, "
                                                                    f"S1 {gg.S1rule.median():.2f}, S2 {gg.S2rule.median():.2f}"))
    summ.append(dict(k=k, what="c (from W7)", value=f"{c}; solver gap {d.solver_gap.median():.2f}, true gap {d.true_gap.median():.2f}, exact share {ex.mean():.2f}"))
S = pd.DataFrame(summ); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 220)
print(S.to_string(index=False))
P = pd.concat(per_inst); P.to_csv(os.path.join(HERE, "results_w8", "per_instance.csv"), index=False); S.to_csv(os.path.join(HERE, "results_w8", "summary.csv"), index=False)
print(P[P.k == 1][["name", "exact", "S1", "S2", "bound", "inc", "blendc", "S1rule", "S2rule", "solver_gap", "true_gap"]].round(2).to_string(index=False))
