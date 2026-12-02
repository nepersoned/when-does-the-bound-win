"""Build 40 CFL 100x100 instances (opt by HiGHS 900 s), then HiGHS runs (30 seeds, 0.5 s and 3 s),
dual bound after 30 s and the LP relaxation. Output: data/cfl/{index,runs}.jsonl.
  python -I -u cfl_runs.py build
  python -I -u cfl_runs.py runs
"""
import os, sys, json, importlib.util
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
D = "./data/cfl"; RUNS = 30; NC = NF = 100


def _cg():
    s = importlib.util.spec_from_file_location("cg", os.path.join(HERE, "cfl_gen.py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def _mr():
    s = importlib.util.spec_from_file_location("mr", os.path.join(HERE, "miplib_runs.py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    m.D = D; return m


def build_job(seed):
    CG = _cg(); name = f"cfl_{NC}x{NF}_{seed}"; CG.write_mps(name, *CG.gen(seed, NC, NF)); full = CG.solve(name, 900.0)
    return dict(seed=seed, name=name, set="cal" if seed % 2 == 0 else "tgt", opt=full["obj"] if full["status"] == "Optimal" else None,
                status=full["status"], sec=full["sec"])


def run_job(a):
    name, seed, limit, relax = a; MR = _mr()
    try: r = MR.one(name, seed, relax=relax, limit=limit)
    except Exception as e: r = dict(name=name, seed=seed, error=str(e)[:200])
    r["limit"] = limit; r["relax"] = relax; return r


if __name__ == "__main__":
    if sys.argv[1] == "build":
        with Pool(6) as p, open(D + "/index.jsonl", "w") as fh:
            for r in p.imap_unordered(build_job, range(40)):
                fh.write(json.dumps(r) + "\n"); fh.flush(); print(r, flush=True)
    else:
        idx = [json.loads(l) for l in open(D + "/index.jsonl")]; names = [r["name"] for r in idx if r["opt"] is not None]
        jobs = [(n, s, t, False) for t in (0.5, 3.0) for n in names for s in range(RUNS)] + [(n, 0, 30.0, False) for n in names] + [(n, 0, 60.0, True) for n in names]
        with Pool(6) as p, open(D + "/runs.jsonl", "w") as fh:
            for i, r in enumerate(p.imap_unordered(run_job, jobs)):
                fh.write(json.dumps(r) + "\n"); fh.flush()
                if i % 300 == 0: print(i, len(jobs), flush=True)
        print("done")
