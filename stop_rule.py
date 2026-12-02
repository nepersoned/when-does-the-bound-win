"""Stopping decisions from the certified gap, the guide's estimate, E5 and the minimum.
Output: results_w8/stop_rule.log / .csv.   python -I -u stop_rule.py
"""
import os, importlib.util, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
s_ = importlib.util.spec_from_file_location("ge", os.path.join(HERE, "guide_e2e.py")); GE = importlib.util.module_from_spec(s_); s_.loader.exec_module(GE)
import numpy as np, pandas as pd

CS = GE.CS; E5C = 0.588; rng = np.random.default_rng(23)


def decide(x, c, eps):
    m, L, LB = x["m"], x["L"], x["LB"]
    truth = (m - L) / np.abs(m) <= eps   # corrected: same denominator as CERT (registered run used |L|: stop_rule_registered.log)
    est = lambda cc: np.clip(LB + cc * (m - LB), LB, m)
    out = {"truth": truth, "CERT": (m - LB) / np.abs(m) <= eps, "MIN": np.ones_like(m, bool),
           "E5": (m - est(E5C)) / np.abs(m) <= eps, "GUIDE": (m - est(c)) / np.abs(m) <= eps}
    return out


def score(acc):
    t = np.concatenate(acc["truth"]); res = {}
    for k in ("CERT", "GUIDE", "E5", "MIN"):
        d = np.concatenate(acc[k]); tp = (d & t).sum(); fp = (d & ~t).sum(); tn = (~d & ~t).sum()
        rec = tp / max(t.sum(), 1); spec = tn / max((~t).sum(), 1); fsr = fp / max(d.sum(), 1)
        res[k] = dict(recall=rec, fsr=fsr, bacc=(rec + spec) / 2, stop=d.mean())
    return res, t.mean()


def run(name, U, eps_mode):
    weise = isinstance(U, dict)
    units = list(U.values()) if weise else U
    allx = [x for u in units for x in u]
    eps = float(np.median(np.concatenate([(x["m"] - x["L"]) / np.abs(x["m"]) for x in allx]))) if eps_mode == "median" else 0.01
    if weise: splits = [([x for j, u in enumerate(units) if j != i for x in u], [units[i]]) for i in range(len(units))]
    else:
        splits = []
        for _ in range(200):
            p = rng.permutation(len(units)); splits.append(([x for i in p[:5] for x in units[i]], [units[i] for i in p[5:]]))
    acc = {k: [] for k in ("truth", "CERT", "GUIDE", "E5", "MIN")}
    for cal, te in splits:
        exact = np.mean([x["gamma"] <= 1e-12 for x in cal]) > 0.5
        c = 0.0 if exact else float(CS[int(np.argmin(np.median(np.stack([x["blend"] for x in cal]), 0)))])
        for u in te:
            for x in u:
                d = decide(x, c, eps)
                for k in acc: acc[k].append(d[k])
    res, base = score(acc)
    return eps, base, res


if __name__ == "__main__":
    wins = {"JSP small / weak", "JSP small / strong", "JSP hard ILS / strong", "JSP hard ILS / cpsat10", "TSP 2opt large / weak", "TSP 2opt large / hk", "GAP large / lp"}
    rows = []
    for name, U in GE.classes():
        for mode in ("median", "1pct"):
            eps, base, res = run(name, U, mode)
            r = dict(cls=name, eps_mode=mode, eps=eps, good=base)
            for k, v in res.items():
                for kk, vv in v.items(): r[f"{k}_{kk}"] = vv
            rows.append(r)
            print(f"{name:32s} {mode:6s} eps {eps*100:6.2f}% good {base:.2f} | " + " | ".join(f"{k} rec {v['recall']:.2f} fsr {v['fsr']:.2f} bacc {v['bacc']:.2f}" for k, v in res.items()), flush=True)
    D = pd.DataFrame(rows); D.to_csv(os.path.join(HERE, "results_w8", "stop_rule.csv"), index=False)
    M = D[D.eps_mode == "median"]
    n1 = (M.GUIDE_bacc > M.CERT_bacc + 1e-12).sum(); print(f"\nS1 GUIDE bacc > CERT on {n1} of {len(M)} (>= 10) ->", "HELD" if n1 >= 10 else "FAILED")
    W = M[M.cls.isin(wins)]
    ok2 = ((W.GUIDE_fsr <= 0.25) & (W.GUIDE_recall >= 2 * W.CERT_recall)).all()
    print("S2 on the 7 guide wins: fsr", W.GUIDE_fsr.round(2).tolist(), "recall", W.GUIDE_recall.round(2).tolist(), "CERT recall", W.CERT_recall.round(2).tolist(), "->", "HELD" if ok2 else "FAILED")
    n3 = (M.GUIDE_bacc > M.E5_bacc + 1e-12).sum(); print(f"S3 GUIDE bacc > E5 on {n3} of {len(M)} (>= 9) ->", "HELD" if n3 >= 9 else "FAILED")
    P = D[D.eps_mode == "1pct"]
    print(f"[descr] eps 1%: GUIDE bacc > CERT on {(P.GUIDE_bacc > P.CERT_bacc + 1e-12).sum()} of {len(P)}; median recall GUIDE {P.GUIDE_recall.median():.2f} CERT {P.CERT_recall.median():.2f}; median fsr GUIDE {P.GUIDE_fsr.median():.2f}")
