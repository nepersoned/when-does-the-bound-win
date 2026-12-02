"""MIPLIB 2017 benchmark slice: HiGHS runs with different random seeds and a short time limit (the incumbent is the run value),
the dual bound at the time limit, and the LP relaxation. Optima from miplib2017-v31.solu. Values are converted to
minimisation. Output: data/miplib/{pilot,runs}.jsonl.
  python -I -u miplib_runs.py pilot          # seed 0, T = 5 s, all candidates
  python -I -u miplib_runs.py runs <names>   # RUNS seeds per selected instance
"""
import os, sys, json, time
from multiprocessing import Pool
import numpy as np

D = "./data/miplib"; T = 5.0; RUNS = 30; PROCS = 6


def solu():
    return {l.split()[1]: float(l.split()[2]) for l in open(D + "/miplib2017-v31.solu") if l.startswith("=opt=")}


def one(name, seed, relax=False, limit=T):
    import highspy
    h = highspy.Highs(); h.setOptionValue("output_flag", False)
    rs = h.readModel(f"{D}/mps/{name}.mps"); assert rs == highspy.HighsStatus.kOk, rs
    sense = 1.0 if h.getLp().sense_ == highspy.ObjSense.kMinimize else -1.0
    h.setOptionValue("threads", 1); h.setOptionValue("time_limit", float(limit)); h.setOptionValue("random_seed", int(seed))
    if relax: h.setOptionValue("solve_relaxation", True)
    t0 = time.time(); h.run(); info = h.getInfo(); st = h.modelStatusToString(h.getModelStatus())
    obj = info.objective_function_value; dual = info.mip_dual_bound
    ok = info.primal_solution_status == 2
    return dict(name=name, seed=seed, relax=relax, status=st, sec=round(time.time() - t0, 2), sense=sense,
                val=float(sense * obj) if ok else None, dual=(float(sense * dual) if np.isfinite(dual) else None))


def pilot_job(name):
    try:
        r = one(name, 0); lp = one(name, 0, relax=True, limit=60)
        r["lp"] = lp["val"]; return r
    except Exception as e:
        return dict(name=name, error=str(e)[:200])


def run_job(args):
    name, seed, limit = args
    try: r = one(name, seed, limit=limit)
    except Exception as e: r = dict(name=name, seed=seed, error=str(e)[:200])
    r["limit"] = limit; return r


if __name__ == "__main__":
    opt = solu(); mode = sys.argv[1]
    if mode == "pilot":
        names = [l.strip() for l in open(D + "/candidates.txt") if l.strip() and os.path.exists(f"{D}/mps/{l.strip()}.mps")]
        with Pool(PROCS) as p, open(D + "/pilot.jsonl", "w") as fh:
            for r in p.imap_unordered(pilot_job, names):
                r["opt"] = opt.get(r["name"]); fh.write(json.dumps(r) + "\n"); fh.flush(); print(r, flush=True)
    elif mode == "runs":   # seeds 0..29 at T1 = 1 s and T5 = 5 s; dual bound of seed 0 after 30 s
        R = [json.loads(l) for l in open(D + "/pilot.jsonl")]
        names = sorted(r["name"] for r in R if r.get("val") is not None and r.get("opt") is not None and r["status"] != "Optimal"
                       and (r["val"] - r["opt"]) / max(abs(r["opt"]), 1) > 1e-6)
        assert len(names) == 60, len(names)
        open(D + "/selected.txt", "w").write("\n".join(names))
        jobs = [(n, s, t) for t in (1.0, 5.0) for n in names for s in range(RUNS)] + [(n, 0, 30.0) for n in names]
        done = set()
        if os.path.exists(D + "/runs.jsonl"):
            done = {(r["name"], r["seed"], r["limit"]) for r in map(json.loads, open(D + "/runs.jsonl")) if "limit" in r}
        jobs = [j for j in jobs if j not in done]
        with Pool(PROCS) as p, open(D + "/runs.jsonl", "a") as fh:
            for i, r in enumerate(p.imap_unordered(run_job, jobs)):
                r["opt"] = opt.get(r["name"]); fh.write(json.dumps(r) + "\n"); fh.flush()
                if i % 200 == 0: print(i, len(jobs), flush=True)
        print("done", len(jobs))
