"""T-ILS analysis: same as the real-bound part of eval_tsp.py, on the ILS runs.
Also paired gains against the best uncalibrated alternative.
  python -I eval_tsp_ils.py [runs file]
"""
import os, sys, json, importlib.util
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
s = importlib.util.spec_from_file_location("w6", os.path.join(HERE, "eval_w6.py")); W6 = importlib.util.module_from_spec(s); s.loader.exec_module(W6)
import numpy as np, pandas as pd
path = sys.argv[1] if len(sys.argv) > 1 else "./data/tsp_ils_runs.jsonl"
R = [json.loads(l) for l in open(path)]
gaps = [(np.median(r["values"]) - r["opt"]) / r["opt"] * 100 for r in R]
print(path, "instances", len(R), "median run gap %", round(float(np.median(gaps)), 3), "hit share", round(float(np.mean([np.mean(np.array(r['values']) <= r['opt']) for r in R])), 3))
per = {"small": [], "large": []}
for r in R:
    v = np.array(r["values"], float)
    e = W6.task_errors(v, "tsp_" + r["instance"], float(r["opt"]), {"weak": r["lb_weak"], "strong": r["lb_hk"]})
    if e: per["small" if r["n"] <= 150 else "large"].append(e)
print("H>0 small/large:", len(per["small"]), len(per["large"]))
allg = [x["strong"]["gamma"] for x in per["small"] + per["large"]]; allm = [x["strong"]["E1"] for x in per["small"] + per["large"]]
print("HK gamma median (all)", round(float(np.median(allg)), 3), " gamma*_min k=10 (all)", round(float(np.median(allm)), 3))
rows = []
for b in ("weak", "strong"):
    sm = [x[b] for x in per["small"]]; lg = [x[b] for x in per["large"]]
    r1, cols = W6.evaluate(sm, lg, "P1")
    row = dict(bound=b, gamma_large=round(float(np.median([x["gamma"] for x in lg])), 3), c=r1["c_cal"])
    for k_ in ("bound only", "min", "E5", "E8", "calibrated c"): row[k_] = round(float(np.median(cols[k_])), 3)
    for alt in ("bound only", "E8", "E5", "min"):
        g = np.array(cols[alt]) - np.array(cols["calibrated c"]); lo, hi = W6.boot_ci(g)
        row["gain vs " + alt] = f"{np.median(g):+.3f} [{lo:+.3f},{hi:+.3f}]"
    rows.append(row)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(pd.DataFrame(rows).to_string(index=False))

# 20% splits over all tasks with H>0 (calibration and target drawn from the same mix of sizes)
rng = np.random.default_rng(3); allt = [x["strong"] for x in per["small"] + per["large"]]; reps = []
for _ in range(200):
    p = rng.permutation(len(allt)); nc = max(1, round(0.2 * len(allt)))
    r_, cols_ = W6.evaluate([allt[i] for i in p[:nc]], [allt[i] for i in p[nc:]], "P2")
    g_ = np.array(cols_["bound only"]) - np.array(cols_["calibrated c"])
    reps.append((r_["c_cal"], r_["calibrated c"], r_["bound only"], r_["E5"], np.median(g_)))
R2 = np.array(reps)
print("20% splits (HK): c", np.median(R2[:, 0]), "blend", round(np.median(R2[:, 1]), 3), "bound", round(np.median(R2[:, 2]), 3), "E5", round(np.median(R2[:, 3]), 3),
      "median paired gain", round(np.median(R2[:, 4]), 3), "middle 95% of splits", np.percentile(R2[:, 4], [2.5, 97.5]).round(3))
