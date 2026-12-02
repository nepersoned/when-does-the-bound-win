"""MIP analysis: GAP, 50 local-search runs per instance, LP and HiGHS-10s bounds, k = 10.
  python -I eval_mip.py
"""
import os, json, importlib.util
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
s = importlib.util.spec_from_file_location("w6", os.path.join(HERE, "eval_w6.py")); W6 = importlib.util.module_from_spec(s); s.loader.exec_module(W6)
import numpy as np

R = [json.loads(l) for l in open("./data/gap/runs.jsonl")]
rng = np.random.default_rng(13)
print("instances", len(R), "| median run gap %:", round(float(np.median([(np.median(r["values"]) - r["opt"]) / r["opt"] * 100 for r in R])), 2),
      "| LP gap % (median):", round(float(np.median([(r["opt"] - r["lp"]) / r["opt"] * 100 for r in R])), 3))
for bname, key in (("LP", "lp"), ("HiGHS 10 s", "dual10")):
    per = {"small": [], "large": [], "hard": []}
    for r in R:
        LB = np.floor(r[key] + 1e-6) if key == "lp" else r[key]
        LB = float(np.ceil(r[key] - 1e-6))   # integer costs: round bound up
        e = W6.task_errors(np.array(r["values"], float), r["name"], float(r["opt"]), {"b": LB})
        if not e: continue
        per[r["tag"]].append(e["b"])
        if r["tag"] == "large" and not r["closed10"]: per["hard"].append(e["b"])
    print(f"\n== bound {bname}: tasks with H>0 small {len(per['small'])}, large {len(per['large'])} (not closed in 10 s: {len(per['hard'])})")
    for grp in ("small", "large", "hard"):
        T = per[grp]
        if not T: continue
        g = np.array([t["gamma"] for t in T]); gm = np.array([t["E1"] for t in T])
        rho = g / np.maximum(gm, 1e-9)
        print(f"  {grp}: gamma {np.median(g):.3f}, gamma*_min {np.median(gm):.3f}, rho {np.median(rho):.2f}; bound {np.median([t['E2'] for t in T]):.3f}, "
              f"min {np.median(gm):.3f}, E5 {np.median([t['E5'] for t in T]):.3f}, E8 {np.median([t['E8'] for t in T]):.3f}")
        # M2: E5 regret vs better of bound and minimum, in units of gamma*_min (per task median-level)
        reg = np.array([(t["E5"] - min(t["E2"], t["E1"])) / max(t["E1"], 1e-9) for t in T])
        print(f"     E5 regret / gamma*_min: median {np.median(reg):.2f}, max {reg.max():.2f}, share > 0.6: {np.mean(reg > 0.6):.2f}")
    for tgt in ("large", "hard"):
        if not per[tgt]: continue
        r1, cols = W6.evaluate(per["small"], per[tgt], "P1")
        out = f"  transfer small->{tgt}: c {r1['c_cal']:.2f}, blend {np.median(cols['calibrated c']):.3f}"
        for alt in ("bound only", "E5", "E8"):
            gg = np.array(cols[alt]) - np.array(cols["calibrated c"]); lo, hi = W6.boot_ci(gg)
            out += f" | vs {alt}: {np.median(gg):+.3f} [{lo:+.3f},{hi:+.3f}]"
        print(out)
        T = per[tgt]; n = len(T); sp = []
        for _ in range(200):
            p = rng.permutation(n); nc = max(1, round(0.2 * n)); cal, te = p[:nc], p[nc:]
            ci = int(np.argmin(np.median(np.stack([T[j]["blend"] for j in cal]), 0)))
            sp.append((W6.CS[ci], np.median([T[j]["blend"][ci] for j in te]), np.median([T[j]["E2"] - T[j]["blend"][ci] for j in te]), np.median([T[j]["E5"] - T[j]["blend"][ci] for j in te])))
        sp = np.array(sp)
        print(f"  20% within {tgt}: c {np.median(sp[:,0]):.2f}, blend {np.median(sp[:,1]):.3f}, gain vs bound {np.median(sp[:,2]):+.3f} (middle 95% {np.percentile(sp[:,2],[2.5,97.5]).round(3)}), gain vs E5 {np.median(sp[:,3]):+.3f}")
