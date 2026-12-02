"""Set cover runs (HiGHS seeds, 1 s / 5 s; LP and dual bounds after 5 s / 30 s) and cell builder for homog_analysis.py.
  python -I -u setcover_analysis.py runs
"""
import os, sys, json, importlib.util
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np

D = "./data/setcover"; RUNS = 30


def _mr():
    s = importlib.util.spec_from_file_location("mr", os.path.join(HERE, "miplib_runs.py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    m.D = D; return m


def run_job(a):
    name, seed, limit, relax = a; MR = _mr()
    try: r = MR.one(name, seed, relax=relax, limit=limit)
    except Exception as e: r = dict(name=name, seed=seed, error=str(e)[:200])
    r["limit"] = limit; r["relax"] = relax; return r


def selected():
    idx = [json.loads(l) for l in open(D + "/index.jsonl")]
    return sorted([r for r in idx if r.get("open5", True) and r["opt"] is not None], key=lambda r: r["seed"])


def build():
    s_ = importlib.util.spec_from_file_location("rp", os.path.join(HERE, "rho_proxy.py")); RP = importlib.util.module_from_spec(s_); s_.loader.exec_module(RP)
    sel = selected(); half = {r["name"]: ("cal" if i % 2 == 0 else "tgt") for i, r in enumerate(sel)}; opt = {r["name"]: r["opt"] for r in sel}
    runs, dual, lp = {}, {}, {}
    for r in map(json.loads, open(D + "/runs.jsonl")):
        if "error" in r or r["name"] not in opt: continue
        if r.get("relax"): lp[r["name"]] = r["val"]; continue
        if r["limit"] == 30.0: dual[(r["name"], "dual30")] = r["dual"]; continue
        if r["limit"] == 5.0 and r["seed"] == 0: dual[(r["name"], "dual5")] = r["dual"]
        if r["val"] is not None: runs.setdefault((r["name"], "T1" if r["limit"] == 1.0 else "T5"), []).append(r["val"])
    cells = {}
    for n in opt:
        L = float(opt[n])
        for rt in ("T1", "T5"):
            v = runs.get((n, rt), [])
            if len(v) < 20: continue
            v = np.asarray(v, float)
            if np.median(v) - L <= 1e-9 * max(1, abs(L)): continue
            for bk in ("lp", "dual5", "dual30"):
                LB = lp.get(n) if bk == "lp" else dual.get((n, bk))
                if LB is None or not np.isfinite(LB): continue
                x = RP.inst(v, f"{os.path.basename(D)}_{n}_{rt}_{bk}", L, min(float(LB), L))
                if x: x["v"] = v; cells.setdefault((half[n], f"{rt}/{bk}"), []).append(x)
    return cells


if __name__ == "__main__" and sys.argv[1] == "runs":
    sel = [r["name"] for r in selected()]; print("selected", len(sel), flush=True)
    jobs = [(n, s, t, False) for t in (1.0, 5.0) for n in sel for s in range(RUNS)] + [(n, 0, 30.0, False) for n in sel] + [(n, 0, 60.0, True) for n in sel]
    with Pool(6) as p, open(D + "/runs.jsonl", "w") as fh:
        for i, r in enumerate(p.imap_unordered(run_job, jobs)):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if i % 200 == 0: print(i, len(jobs), flush=True)
    print("done")
