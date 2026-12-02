"""Factory test set for v2: per instance 50 independent heuristic runs, a cheap lower bound, the proven optimum.
Output: ./data/processed/factory.npz-free layout:
  factory_tasks/<id>.npy (run values), index_factory.csv (task_id, family, lb, opt, n, gap_lb)
Only instances with a proven optimum are kept (PSPLIB j30 opt table; ScheduleOpt jobshop status 'closed').
"""
import os, re, json, zipfile, csv
import numpy as np

LOCAL = "./data"
OUT = os.path.join(LOCAL, "processed")
os.makedirs(os.path.join(OUT, "factory_tasks"), exist_ok=True)
rows = []

# PSPLIB j30 optima: lines "param instance makespan cpu"
opt = {}
src = "./raw/psplib/sm/j30_opt.html"
for line in open(src, encoding="latin-1"):
    p = line.split()
    if len(p) >= 3 and p[0].isdigit() and p[1].isdigit() and p[2].isdigit():
        opt[f"j30{p[0]}_{p[1]}"] = int(p[2])
for line in open(os.path.join(LOCAL, "factory_runs", "out_j30.jsonl")):
    r = json.loads(line)
    if r["instance"] in opt:
        v = np.array(r["values"], float)
        tid = "rcpsp_" + r["instance"]
        np.save(os.path.join(OUT, "factory_tasks", tid + ".npy"), v, allow_pickle=False)
        rows.append(dict(task_id=tid, family="rcpsp", lb=r["lb"], opt=opt[r["instance"]], n=len(v)))

# Job shop: closed instances only
bks = json.loads(zipfile.ZipFile("./raw/scheduleopt/benchmarks-main.zip")
                 .read("benchmarks-main/jobshop/solutions/bks.json"))
closed = {b["instance"]: b["upper_bound"] for b in bks if b["status"] == "closed"}
for line in open(os.path.join(LOCAL, "factory_runs", "out_jsp.jsonl")):
    r = json.loads(line)
    if r["instance"] in closed:
        v = np.array(r["values"], float)
        tid = "jsp_" + r["instance"]
        np.save(os.path.join(OUT, "factory_tasks", tid + ".npy"), v, allow_pickle=False)
        rows.append(dict(task_id=tid, family="jsp", lb=r["lb"], opt=closed[r["instance"]], n=len(v)))

for r in rows:
    v = np.load(os.path.join(OUT, "factory_tasks", r["task_id"] + ".npy"))
    r["min_run"] = float(v.min()); r["hit_frac"] = float(np.mean(v <= r["opt"]))
    r["lb_gap_rel"] = (r["opt"] - r["lb"]) / r["opt"]
    assert r["lb"] <= r["opt"] <= v.min() + 1e-9, r  # bound valid, runs never beat the optimum
with open(os.path.join(OUT, "index_factory.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
import pandas as pd
d = pd.DataFrame(rows)
print(d.groupby("family").agg(n=("task_id", "size"), hit=("hit_frac", "mean"),
                              lb_gap=("lb_gap_rel", "median")).round(3).to_string())
