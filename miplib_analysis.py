"""MIPLIB analysis (test 5): transfer, Proposition 1 check, guide. Output: results_w8/miplib_test5.log / .csv.
  python -I -u miplib_analysis.py
"""
import os, json, importlib.util, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
s_ = importlib.util.spec_from_file_location("rp", os.path.join(HERE, "rho_proxy.py")); RP = importlib.util.module_from_spec(s_); s_.loader.exec_module(RP)
import numpy as np, pandas as pd
from scipy.stats import spearmanr

D = "./data/miplib"; CS = RP.CS; E5I = int(np.argmin(np.abs(CS - 0.588)))


def load():
    pilot = {r["name"]: r for r in map(json.loads, open(D + "/pilot.jsonl"))}
    names = [l.strip() for l in open(D + "/selected.txt") if l.strip()]
    runs = {}; dual = {}
    for r in map(json.loads, open(D + "/runs.jsonl")):
        if "error" in r: continue
        if r["limit"] == 30.0: dual[(r["name"], "dual30")] = r["dual"]; continue
        if r["limit"] == 5.0 and r["seed"] == 0: dual[(r["name"], "dual5")] = r["dual"]
        if r["val"] is not None: runs.setdefault((r["name"], "T1" if r["limit"] == 1.0 else "T5"), []).append(r["val"])
    return pilot, names, runs, dual


def build():
    pilot, names, runs, dual = load()
    split = {n: ("cal" if i % 2 == 0 else "tgt") for i, n in enumerate(names)}   # odd positions (1st, 3rd, ...) calibration
    cells = {}; drop = []
    for n in names:
        L = float(pilot[n]["opt"])
        for rt in ("T1", "T5"):
            v = runs.get((n, rt), [])
            if len(v) < 20: drop.append((n, rt, len(v))); continue
            v = np.asarray(v, float)
            if np.median(v) - L <= 1e-9 * max(1, abs(L)): drop.append((n, rt, "H=0")); continue
            for bk in ("lp", "dual5", "dual30"):
                LB = pilot[n]["lp"] if bk == "lp" else dual.get((n, bk))
                if LB is None or not np.isfinite(LB): continue
                LB = min(float(LB), L)                      # guard against tolerance overshoot
                x = RP.inst(v, f"mip_{n}_{rt}_{bk}", L, LB)
                if x: x["name"] = n; x["v"] = v; cells.setdefault((split[n], bk, rt), []).append(x)
    return cells, drop, names


if __name__ == "__main__":
    cells, drop, names = build()
    print("instances", len(names), "dropped instance/run types:", len(drop), drop[:12])
    info = {}
    for key, T in sorted(cells.items()):
        B = np.median(np.stack([t["blend"] for t in T]), 0); ci = int(np.argmin(B))
        info[key] = dict(T=T, c=float(CS[ci]), rho=float(np.median([RP.rho(t) for t in T])), gamma=float(np.median([t["gamma"] for t in T])),
                         gmin=float(np.median([t["gmin"] for t in T])), best=float(B[ci]), exact=float(np.mean([t["gamma"] <= 1e-12 for t in T])),
                         bound=float(np.median([t["gamma"] for t in T])), E5=float(B[E5I]), E8=float(np.median([t["E8err"] for t in T])),
                         mn=float(np.median([t["gmin"] for t in T])))
        I = info[key]
        print(f"cell {key}: n {len(T)}, rho {I['rho']:.2f}, gamma {I['gamma']:.3f} (exact {I['exact']:.2f}), gamma*_min {I['gmin']:.3f}, best c {I['c']:.2f} (err {I['best']:.3f}) | bound {I['bound']:.3f} min {I['mn']:.3f} E5 {I['E5']:.3f} E8 {I['E8']:.3f}", flush=True)
    keys = list(info); rows = []
    for kc in [k for k in keys if k[0] == "cal"]:
        for kt in [k for k in keys if k[0] == "tgt"]:
            C, T = info[kc], info[kt]; cidx = int(np.argmin(np.abs(CS - C["c"]))); tidx = int(np.argmin(np.abs(CS - T["c"])))
            et = float(np.median([t["blend"][cidx] for t in T["T"]])); eb = float(np.median([t["blend"][tidx] for t in T["T"]]))
            rc, rt = C["rho"], T["rho"]; gc, gt = C["gamma"], T["gamma"]
            mm = abs(np.log(rt / rc)) if (np.isfinite(rc) and np.isfinite(rt) and rc > 0 and rt > 0) else (0.0 if rc == rt else np.inf)
            gm = abs(np.log(gt / gc)) if gc > 0 and gt > 0 else (0.0 if gc == gt else np.inf)
            rows.append(dict(cal=f"{kc[1]}/{kc[2]}", tgt=f"{kt[1]}/{kt[2]}", same=(kc[1:] == kt[1:]), rho_cal=rc, rho_tgt=rt, gamma_cal=gc, gamma_tgt=gt,
                             rho_mm=mm, gamma_mm=gm, c_cal=C["c"], c_tgt=T["c"], err_transfer=et, err_best=eb, regret=et - eb,
                             err_E5=T["E5"], err_bound=T["bound"]))
    Dp = pd.DataFrame(rows); pd.set_option("display.width", 250); Dp.to_csv(os.path.join(HERE, "results_w8", "miplib_test5.csv"), index=False)
    print(Dp.round(3).to_string(index=False))
    rm = Dp.rho_mm.replace(np.inf, 1e6); gmm = Dp.gamma_mm.replace(np.inf, 1e6)
    s1 = spearmanr(rm, Dp.regret)[0]; print(f"\nM1 Spearman(rho-mismatch, regret) over {len(Dp)} pairs = {s1:.3f} ->", "HELD" if s1 >= 0.5 else "FAILED")
    near = Dp[Dp.rho_mm <= np.log(1.5)]; far = Dp[Dp.rho_mm > np.log(3)]
    for lab, g, ok in (("within x1.5", near, lambda v: v <= 0.05), ("beyond x3", far, lambda v: v >= 0.10)):
        if len(g) == 0: print(f"M2 {lab}: untestable")
        else: v = float(np.median(g.regret)); print(f"M2 {lab}: {len(g)} pairs, median regret {v:.3f} ->", "HELD" if ok(v) else "FAILED")
    s3 = spearmanr([info[k]["rho"] for k in keys], [info[k]["c"] for k in keys])[0]
    print(f"M3 Spearman(rho, c) over {len(keys)} cells = {s3:.3f} ->", "HELD" if s3 >= 0.8 else "FAILED")
    s4 = spearmanr(gmm, Dp.regret)[0]; print(f"M4 rho {s1:.3f} vs gamma {s4:.3f} ->", "HELD" if s1 > s4 else "FAILED")
    # M5 as registered compares "bound beats min" with gamma < gamma*_min, which is the same quantity by definition (gamma*_min is
    # the median of (m-L)/H over the draws), so it holds trivially. Not registered, reported instead: Prop. 1's forecast from
    # the empirical p_k-quantile of all runs of the instance.
    pk = 1 - 2 ** (-1 / 10); agree = []; ag2 = []
    for k, I in info.items():
        for t in I["T"]:
            beats = t["gamma"] < t["gmin"]; ag2.append(True)
            q = (np.quantile(t["v"], pk, method="inverted_cdf") - t["L"]) / t["H"]
            agree.append(beats == (t["gamma"] < q))
    print(f"M5 as registered: {np.mean(ag2):.3f} (true by definition) | [not registered] forecast from the run quantile: agreement {np.mean(agree):.3f} on {len(agree)} instance-cells")
    # descriptive: where real bounds fall
    for bk in ("lp", "dual5", "dual30"):
        for rt in ("T1", "T5"):
            T = [t for s in ("cal", "tgt") for t in cells.get((s, bk, rt), [])]
            if not T: continue
            g = np.array([t["gamma"] for t in T]); r_ = np.array([RP.rho(t) for t in T])
            print(f"[descr] {bk}/{rt}: n {len(T)}, exact {np.mean(g <= 1e-12):.2f}, gamma median {np.median(g):.2f}, rho<0.42 {np.mean(r_ < 0.42):.2f}, rho>1 {np.mean(r_ > 1):.2f}")

    # guide on each bound/run-type cell over all 60 instances, n_cal = 5
    s2 = importlib.util.spec_from_file_location("ge", os.path.join(HERE, "guide_e2e.py")); GE = importlib.util.module_from_spec(s2); s2.loader.exec_module(GE)
    GE.G2MODE = True; bad = []
    for bk in ("lp", "dual5", "dual30"):
        for rt in ("T1", "T5"):
            U = [[t] for s in ("cal", "tgt") for t in cells.get((s, bk, rt), [])]
            m, R = GE.evaluate(f"MIPLIB {bk}/{rt}", U, 5)
            worse_both = m["G2"] > m["E5"] + 1e-9 and m["G2"] > m["bound"] + 1e-9
            if worse_both: bad.append((bk, rt))
            print(f"[guide] {bk}/{rt}: n {len(U)} | bound {m['bound']:.3f} min {m['min']:.3f} E5 {m['E5']:.3f} E8 {m['E8']:.3f} | old guide {m['guide 1-3']:.3f} ({m['verdict']}) G2 {m['G2']:.3f} ({m['verdictG2']}) | pick {m['oracle pick']:.3f} | step1 {m['step1 share']:.2f}")
    print("M6 ->", "HELD" if not bad else f"FAILED on {bad}")
