"""Does rho, not gamma, govern weight transfer? Output: results_w8/rho_test3.log / .csv.
  python -I -u rho3_analysis.py
"""
import os, json, importlib.util, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
s_ = importlib.util.spec_from_file_location("rp", os.path.join(HERE, "rho_proxy.py")); RP = importlib.util.module_from_spec(s_); s_.loader.exec_module(RP)
import numpy as np, pandas as pd
from scipy.stats import spearmanr

LOC = "./data/gap_rho3"; CS = RP.CS
HEUR = ("ls", "ils5000", "port30"); SYN = (0.25, 0.75, 2.0)

if __name__ == "__main__":
    idx = [json.loads(l) for l in open(LOC + "/index.jsonl")]
    print("instances:", len(idx), "solved:", sum(1 for r in idx if r.get("lp") is not None),
          {st: sum(1 for r in idx if r["set"] == st and r.get("lp") is not None) for st in ("cal", "tgt")})
    cells = {}
    for l in open(LOC + "/runs.jsonl"):
        r = json.loads(l); L = float(r["opt"])
        for hk in HEUR:
            v = np.asarray(r[hk], float); H = float(np.median(v) - L)
            bounds = {"lp": float(np.ceil(r["lp"] - 1e-6))}
            for g in SYN: bounds[f"g{g}"] = L - g * H if H > 0 else np.nan
            for bk, LB in bounds.items():
                x = RP.inst(v, f"r3_{r['name']}_{hk}_{bk}", L, LB) if np.isfinite(LB) else None
                cells.setdefault((r["set"], bk, hk), []).append(x)
    info = {}
    for key, xs in sorted(cells.items()):
        T = [x for x in xs if x]
        B = np.median(np.stack([t["blend"] for t in T]), 0); ci = int(np.argmin(B))
        info[key] = dict(T=T, c=float(CS[ci]), rho=float(np.median([RP.rho(t) for t in T])), gamma=float(np.median([t["gamma"] for t in T])),
                         gmin=float(np.median([t["gmin"] for t in T])), best=float(B[ci]))
        I = info[key]
        print(f"cell {key}: tasks {len(T)} (H=0: {len(xs)-len(T)}), rho {I['rho']:.2f}, gamma {I['gamma']:.3f}, gamma*_min {I['gmin']:.3f}, best c {I['c']:.2f} (err {I['best']:.3f})", flush=True)
    keys = list(info)
    rows = []
    for kc in [k for k in keys if k[0] == "cal"]:
        for kt in [k for k in keys if k[0] == "tgt"]:
            C, T = info[kc], info[kt]; cidx = int(np.argmin(np.abs(CS - C["c"]))); tidx = int(np.argmin(np.abs(CS - T["c"])))
            err_tr = float(np.median([t["blend"][cidx] for t in T["T"]])); err_best = float(np.median([t["blend"][tidx] for t in T["T"]]))
            rc, rt = C["rho"], T["rho"]; gc, gt = C["gamma"], T["gamma"]
            mm = abs(np.log(rt / rc)) if (np.isfinite(rc) and np.isfinite(rt) and rc > 0 and rt > 0) else (0.0 if rc == rt else np.inf)
            gm = abs(np.log(gt / gc)) if gc > 0 and gt > 0 else (0.0 if gc == gt else np.inf)
            rows.append(dict(cal=f"{kc[1]}/{kc[2]}", tgt=f"{kt[1]}/{kt[2]}", same=(kc[1:] == kt[1:]), bound_cal=kc[1], bound_tgt=kt[1], heur_cal=kc[2], heur_tgt=kt[2],
                             rho_cal=rc, rho_tgt=rt, gamma_cal=gc, gamma_tgt=gt, rho_mm=mm, gamma_mm=gm, c_cal=C["c"], c_tgt=T["c"],
                             err_transfer=err_tr, err_best=err_best, regret=err_tr - err_best))
    D = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    D.to_csv(os.path.join(HERE, "results_w8", "rho_test3.csv"), index=False)
    print(D.drop(columns=["bound_cal", "bound_tgt", "heur_cal", "heur_tgt"]).round(3).to_string(index=False))
    rm = D.rho_mm.replace(np.inf, 1e6); gmm = D.gamma_mm.replace(np.inf, 1e6)
    s1 = spearmanr(rm, D.regret)[0]; print(f"\nD1 Spearman(rho-mismatch, regret) over {len(D)} pairs = {s1:.3f} (>= 0.5) ->", "HELD" if s1 >= 0.5 else "FAILED")
    g2 = D[(D.bound_cal == D.bound_tgt) & D.bound_cal.str.startswith("g") & (D.heur_cal != D.heur_tgt)]
    s2 = spearmanr(g2.rho_mm.replace(np.inf, 1e6), g2.regret)[0]; far2 = g2[g2.rho_mm > np.log(3)]
    v2 = float(np.median(far2.regret)) if len(far2) else np.nan
    ok2 = s2 >= 0.5 and (len(far2) > 0 and v2 >= 0.10)
    print(f"D2 same gamma, different heuristic: {len(g2)} pairs, Spearman {s2:.3f}; beyond x3: {len(far2)} pairs, median regret {v2:.3f} ->", "HELD" if ok2 else "FAILED")
    g3 = D[(D.heur_cal != D.heur_tgt) & (D.rho_mm <= np.log(1.5)) & (D.gamma_mm >= np.log(2))]
    if len(g3) < 3: print(f"D3 rho matched, gamma not: untestable ({len(g3)} pairs)")
    else:
        v3 = float(np.median(g3.regret)); print(f"D3 rho matched (x1.5), gamma differs (>= x2): {len(g3)} pairs, median regret {v3:.3f} ->", "HELD" if v3 <= 0.05 else "FAILED")
        print(g3[["cal", "tgt", "rho_cal", "rho_tgt", "gamma_cal", "gamma_tgt", "regret"]].round(3).to_string(index=False))
    s4g = spearmanr(gmm, D.regret)[0]; print(f"D4 Spearman rho-mismatch {s1:.3f} vs gamma-mismatch {s4g:.3f} ->", "HELD" if s1 > s4g else "FAILED")
    s5 = spearmanr([info[k]["rho"] for k in keys], [info[k]["c"] for k in keys])[0]
    print(f"D5 Spearman(rho, c_cell) over {len(keys)} cells = {s5:.3f} (>= 0.8) ->", "HELD" if s5 >= 0.8 else "FAILED")
    near = D[D.rho_mm <= np.log(1.5)]; far = D[D.rho_mm > np.log(3)]
    for lab, g, ok in (("within x1.5", near, lambda v: v <= 0.05), ("beyond x3", far, lambda v: v >= 0.10)):
        if len(g) == 0: print(f"D6 {lab}: untestable")
        else: v = float(np.median(g.regret)); print(f"D6 {lab}: {len(g)} pairs, median regret {v:.3f} ->", "HELD" if ok(v) else "FAILED")
    n1 = sum(1 for k in keys if info[k]["rho"] >= 1); print(f"D7 cells with rho >= 1: {n1} of {len(keys)} ->", "HELD" if n1 >= 8 else "FAILED")
    # descriptive (not registered): without same-type pairs; gamma-matched-only check
    ns = D[~D.same]; print(f"\n[descriptive] without same-type pairs ({len(ns)}): Spearman rho {spearmanr(ns.rho_mm.replace(np.inf, 1e6), ns.regret)[0]:.3f}, gamma {spearmanr(ns.gamma_mm.replace(np.inf, 1e6), ns.regret)[0]:.3f}")
    gm0 = D[(D.gamma_mm <= np.log(1.25)) & (D.heur_cal != D.heur_tgt)]
    print(f"[descriptive] gamma within x1.25, different heuristic: {len(gm0)} pairs, median regret {np.median(gm0.regret):.3f}; of these rho beyond x3: {(gm0.rho_mm > np.log(3)).sum()}")
