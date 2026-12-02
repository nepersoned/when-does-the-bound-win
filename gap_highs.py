"""Type-D GAP (Chu-Beasley generator), the 80 solved 10x40 instances of rho tests 2 and 3,
with HiGHS incumbents as runs. Writes MPS + index (opt known) into data/gaphighs; runs via setcover_analysis-style jobs.
  python -I -u gap_highs.py mps
  python -I -u gap_highs.py probe
  python -I -u gap_highs.py runs
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
D = "./data/gaphighs"; os.makedirs(D + "/mps", exist_ok=True); RUNS = 30


def write_mps(name, c, w, b):
    import highspy
    m, n = c.shape; h = highspy.Highs(); h.setOptionValue("output_flag", False); inf = highspy.kHighsInf
    N = m * n
    for _ in range(N): h.addVar(0, 1)
    h.changeColsCost(N, np.arange(N, dtype=np.int32), c.ravel().astype(float))
    h.changeColsIntegrality(N, np.arange(N, dtype=np.int32), np.array([highspy.HighsVarType.kInteger] * N))
    for j in range(n):
        idx = np.array([i * n + j for i in range(m)], dtype=np.int32); h.addRow(1.0, 1.0, m, idx, np.ones(m))
    for i in range(m):
        idx = np.array([i * n + j for j in range(n)], dtype=np.int32); h.addRow(-inf, float(b[i]), n, idx, w[i].astype(float))
    h.writeModel(f"{D}/mps/{name}.mps")


def _mr():
    import importlib.util
    s = importlib.util.spec_from_file_location("mr", os.path.join(HERE, "miplib_runs.py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    m.D = D; return m


def run_job(a):
    name, seed, limit, relax = a; MR = _mr()
    try: r = MR.one(name, seed, relax=relax, limit=limit)
    except Exception as e: r = dict(name=name, seed=seed, error=str(e)[:200])
    r["limit"] = limit; r["relax"] = relax; return r


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "mps":
        idx = []
        for tag in ("gap_rho2", "gap_rho3"):
            for r in map(json.loads, open(f"./data/{tag}/index.jsonl")):
                if r.get("lp") is None: continue
                z = np.load(f"./data/{tag}/{r['name']}.npz"); write_mps(r["name"], z["c"], z["w"], z["b"])
                idx.append(dict(name=r["name"], opt=r["opt"], seed=r["seed"]))
        idx.sort(key=lambda r: r["seed"])
        with open(D + "/index.jsonl", "w") as fh:
            for r in idx: fh.write(json.dumps(r) + "\n")
        print("written", len(idx))
    elif mode == "probe":
        MR = _mr(); idx = [json.loads(l) for l in open(D + "/index.jsonl")]
        for r in idx[:2]:
            for lim in (1.0, 5.0):
                v = [MR.one(r["name"], s, limit=lim)["val"] for s in range(6)]
                print(r["name"], r["opt"], lim, v, flush=True)
    elif mode == "runs":
        idx = [json.loads(l) for l in open(D + "/index.jsonl")]; names = [r["name"] for r in idx]
        jobs = [(n, s, t, False) for t in (1.0, 5.0) for n in names for s in range(RUNS)] + [(n, 0, 30.0, False) for n in names] + [(n, 0, 60.0, True) for n in names]
        with Pool(6) as p, open(D + "/runs.jsonl", "w") as fh:
            for i, r in enumerate(p.imap_unordered(run_job, jobs)):
                fh.write(json.dumps(r) + "\n"); fh.flush()
                if i % 300 == 0: print(i, len(jobs), flush=True)
        print("done")
