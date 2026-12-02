"""W8: as W7 on the new closed job shops in jsp_hard2; first a filter run (8 workers, 10 s) drops instances CP-SAT proves optimal.
For each of the 32 hard job shops: 20 independent CP-SAT runs (seeds 0..19, 1 search worker, 10 s each). Each run gives an
incumbent (a 'run value') and a dual bound. Stored to results_w7/cpsat_runs.jsonl; analysed by eval_w7.py.
  python -I cpsat_runs.py [workers]
"""
import os, sys, json, time, importlib.util
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
LOC = "./data"
OUT = os.path.join(HERE, "results_w8"); os.makedirs(OUT, exist_ok=True)
SEEDS, LIMIT = 20, 10.0


def job(name):
    s = importlib.util.spec_from_file_location("fg", os.path.join(HERE, "factory_gen.py")); fg = importlib.util.module_from_spec(s); s.loader.exec_module(fg)
    s = importlib.util.spec_from_file_location("cp", os.path.join(HERE, "bounds_cpsat.py")); cp = importlib.util.module_from_spec(s); s.loader.exec_module(cp)
    from ortools.sat.python import cp_model
    inst = fg.read_jsp(f"{LOC}/jsp_hard2/{name}.json"); vals, lbs = [], []; t0 = time.time()
    for seed in range(SEEDS):
        model, _ = cp.jsp_model(inst)
        sol = cp_model.CpSolver(); sol.parameters.max_time_in_seconds = LIMIT; sol.parameters.num_workers = 1
        sol.parameters.random_seed = seed; sol.parameters.randomize_search = True
        st = sol.Solve(model)
        vals.append(float(sol.ObjectiveValue()) if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None)
        lbs.append(float(sol.BestObjectiveBound()))
    return dict(instance=name, values=vals, bounds=lbs, seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    names = sorted(f[:-5] for f in os.listdir(f"{LOC}/jsp_hard2") if f.endswith(".json"))
    fp = os.path.join(OUT, "filter.json")
    filt = json.load(open(fp)) if os.path.exists(fp) else {}
    s_ = importlib.util.spec_from_file_location("fg", os.path.join(HERE, "factory_gen.py")); fg = importlib.util.module_from_spec(s_); s_.loader.exec_module(fg)
    s_ = importlib.util.spec_from_file_location("cp", os.path.join(HERE, "bounds_cpsat.py")); cp = importlib.util.module_from_spec(s_); s_.loader.exec_module(cp)
    for n in names:
        if n in filt: continue
        model, _ = cp.jsp_model(fg.read_jsp(f"{LOC}/jsp_hard2/{n}.json"))
        lb, ub, st, sec = cp.solve(model, None, 10.0)
        filt[n] = dict(lb=lb, ub=ub, status=st); json.dump(filt, open(fp, "w"), indent=0); print("filter", n, lb, ub, st, flush=True)
    names = [n for n in names if filt[n]["status"] != "OPTIMAL"]
    print("kept", len(names), "of", len(filt), flush=True)
    path = os.path.join(OUT, "cpsat_runs.jsonl")
    done = {json.loads(l)["instance"] for l in open(path)} if os.path.exists(path) else set()
    with Pool(w) as pool, open(path, "a") as fh:
        for rec in pool.imap_unordered(job, [n for n in names if n not in done]):
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(rec["instance"], min(v for v in rec["values"] if v is not None), max(rec["bounds"]), rec["seconds"], flush=True)
