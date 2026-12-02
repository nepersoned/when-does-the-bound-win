"""Fresh GAP instances (seeds 100-119; sizes 5x20, 5x30, 5x40), HiGHS optimum (600 s), LP bound,
800 local-search restarts per instance. Output: data/gap_rho/index.jsonl, restarts.jsonl.
  python -I -u gap_rho.py
"""
import os, json, time, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
G = _load("gap_gen"); RN = _load("gap_runs")
import numpy as np

OUT = "./data/gap_rho"; os.makedirs(OUT, exist_ok=True)
SIZES = [(5, 20), (5, 30), (5, 40)]; SEEDS = range(100, 120); RESTARTS = 800

idx_p, run_p = OUT + "/index.jsonl", OUT + "/restarts.jsonl"
done = {json.loads(l)["name"] for l in open(idx_p)} if os.path.exists(idx_p) else set()
with open(idx_p, "a") as fh:
    for m, n in SIZES:
        for s in SEEDS:
            name = f"gaprho_{m}x{n}_{s}"
            if name in done: continue
            c, w, b = G.gen(m, n, 7919 * m + 104729 * n + s)
            full = G.solve(c, w, b, 600)
            rec = dict(name=name, m=m, n=n, seed=s, status=full["status"], opt=full["obj"], gap=full["gap"], sec=full["sec"])
            if full["status"] == 0 and full["gap"] <= 1e-9:
                rec["lp"] = G.lp_bound(c, w, b); np.savez(f"{OUT}/{name}.npz", c=c, w=w, b=b)
            fh.write(json.dumps(rec) + "\n"); fh.flush(); print(rec, flush=True)

idx = [json.loads(l) for l in open(idx_p)]
done = {json.loads(l)["name"] for l in open(run_p)} if os.path.exists(run_p) else set()
with open(run_p, "a") as fh:
    for rec in idx:
        if rec.get("lp") is None or rec["name"] in done: continue
        z = np.load(f"{OUT}/{rec['name']}.npz"); t0 = time.time()
        res = [RN.run(z["c"], z["w"], z["b"], s) for s in range(RESTARTS)]
        vals = [float(v) for v, _ in res]
        assert np.nanmin(vals) >= rec["opt"] - 1e-6 and rec["lp"] <= rec["opt"] + 1e-6, rec["name"]
        fh.write(json.dumps(dict(name=rec["name"], n=rec["n"], opt=rec["opt"], lp=rec["lp"], values=vals,
                                 infeasible=int(sum(t for _, t in res)), sec=round(time.time() - t0, 1))) + "\n"); fh.flush()
        print(rec["name"], rec["opt"], min(vals), float(np.median(vals)), round(time.time() - t0, 1), flush=True)
print("done")
