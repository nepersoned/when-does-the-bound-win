"""Weise moptipy JSSP logs -> tasks.
One task = (algorithm setup, instance); attempts = per-run best makespan (23 runs, independent).
Trajectories (record improvements, fes and f) kept for the four proven-optimal instances (dependent attempts).
  python -I build_weise.py
Reads  ./data/raw/weise/jssp/results/<algo>/<inst>/*.txt
Writes ./data/processed/weise_tasks/*.npy, weise_traj/*.npz, index_weise.csv
"""
import os, sys, glob, importlib.util
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("bl", os.path.join(HERE, "bounds_lp.py"))
BL = importlib.util.module_from_spec(_s); _s.loader.exec_module(BL)

LOC = "./data"
RAW = LOC + "/raw/weise/jssp/results"
INST = LOC + "/raw/jsplib/JSPLIB-master/instances"
BKS = LOC + "/raw/weise/jsspInstancesAndResults-master/data-raw/instances/instances_with_bks.txt"
OUT = LOC + "/processed"
OPTIMAL = {"la38", "orb06", "swv14", "ta70"}


def read_orlib(path):
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith("#")]
    n, m = int(rows[0][0]), int(rows[0][1])
    jobs = []
    for r in rows[1:1 + n]:
        v = list(map(int, r)); jobs.append([(v[2 * i], v[2 * i + 1]) for i in range(m)])
    return dict(jobs=jobs, M=m)


def weak_lb(inst):
    load = {}
    for job in inst["jobs"]:
        for mch, p in job:
            load[mch] = load.get(mch, 0) + p
    return max(max(load.values()), max(sum(p for _, p in j) for j in inst["jobs"]))


def parse(path):
    best, fes, fs, prog = None, [], [], False
    for line in open(path):
        s = line.strip()
        if s == "BEGIN_PROGRESS":
            prog = True; continue
        if s == "END_PROGRESS":
            prog = False; continue
        if prog and s and s[0].isdigit():
            a = s.split(";"); fes.append(int(a[0])); fs.append(float(a[2]))
        elif s.startswith("bestF:"):
            best = float(s.split(":")[1])
    return best, np.array(fes, dtype=np.int64), np.array(fs)


def main():
    bks = pd.read_csv(BKS).set_index("inst.id")
    os.makedirs(OUT + "/weise_tasks", exist_ok=True); os.makedirs(OUT + "/weise_traj", exist_ok=True)
    bounds = {}
    for inst in sorted(os.listdir(RAW + "/rs")):
        p = os.path.join(INST, inst)
        if os.path.exists(p):
            I = read_orlib(p); bounds[inst] = (weak_lb(I), max(weak_lb(I), BL.one_machine(I)))
        else:
            bounds[inst] = (np.nan, np.nan)
    print("bounds", bounds, flush=True)
    rows = []
    algos = sorted(os.listdir(RAW))
    for ai, algo in enumerate(algos):
        for inst in sorted(os.listdir(os.path.join(RAW, algo))):
            files = sorted(glob.glob(os.path.join(RAW, algo, inst, "*.txt")))
            finals, trajs = [], []
            for f in files:
                try:
                    b, fe, fv = parse(f)
                except Exception as e:
                    print("skip", f, e); continue
                if b is None:
                    continue
                finals.append(b); trajs.append((fe, fv))
            if len(finals) < 5:
                continue
            tid = f"weise_{algo}__{inst}"
            np.save(os.path.join(OUT, "weise_tasks", tid + ".npy"), np.array(finals))
            if inst in OPTIMAL:
                run = np.concatenate([np.full(len(t[0]), i) for i, t in enumerate(trajs)])
                np.savez_compressed(os.path.join(OUT, "weise_traj", tid + ".npz"), run=run,
                                    fes=np.concatenate([t[0] for t in trajs]), f=np.concatenate([t[1] for t in trajs]))
            lbl, bk = float(bks.loc[inst, "inst.opt.bound.lower"]), float(bks.loc[inst, "inst.bks"])
            rows.append(dict(task_id=tid, algo=algo, family=algo.split("_")[0], inst=inst, n=len(finals),
                             opt=bk if inst in OPTIMAL else np.nan, lb_lit=lbl, bks=bk,
                             lb=bounds[inst][0], lb_strong=bounds[inst][1], min_run=min(finals),
                             hit_frac=float(np.mean(np.array(finals) <= bk)) if inst in OPTIMAL else np.nan))
        if ai % 50 == 0:
            print(ai, "/", len(algos), flush=True)
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "index_weise.csv"), index=False)
    for c in ("opt", "lb", "lb_strong"):
        ok = d.opt.notna() & d[c].notna()
        assert (d.loc[ok, "min_run"] >= d.loc[ok, c] - 1e-9).all(), c
    print("tasks", len(d), "| optimal-instance tasks", int(d.opt.notna().sum()), "| families", d.family.nunique())
    print(d[d.opt.notna()].groupby("inst")[["hit_frac"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
