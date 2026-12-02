"""10x40 GAP, seeds 200-239 (200-219 calibration, 220-239 target), HiGHS optimum (900 s),
bounds LP / HiGHS dual after 1 s / after 10 s; 50 runs each of LS and ILS (20 kicks). Output: data/gap_rho2/.
  python -I -u gap_rho2.py
"""
import os, json, time, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
G = _load("gap_gen"); RN = _load("gap_runs")
import numpy as np

OUT = "./data/gap_rho2"; os.makedirs(OUT, exist_ok=True)
M, N, KICKS, RUNS = 10, 40, 20, 50


def ils(c, w, b, seed):
    """LS run, then KICKS kicks of 3 random reassignments + descent; returns best feasible cost."""
    m, n = c.shape; r = np.random.default_rng(10_000_000 + seed)
    best = np.nan; a = None
    for t in range(200):                                     # feasible start as in gap_runs.run
        a = r.integers(0, m, n).astype(np.int64); cost, ex = RN.ls(c, w, b, a)
        if ex <= 1e-9: best = cost; break
    if not np.isfinite(best): return np.nan
    cur = a.copy(); cur_cost = best
    for _ in range(KICKS):
        a2 = cur.copy(); js = r.choice(n, 3, replace=False); a2[js] = r.integers(0, m, 3)
        cost, ex = RN.ls(c, w, b, a2)
        if ex <= 1e-9 and cost <= cur_cost:
            cur, cur_cost = a2, cost
            best = min(best, cost)
    return float(best)


idx_p, run_p = OUT + "/index.jsonl", OUT + "/runs.jsonl"
done = {json.loads(l)["name"] for l in open(idx_p)} if os.path.exists(idx_p) else set()
with open(idx_p, "a") as fh:
    for s in range(200, 240):
        name = f"gaprho2_{M}x{N}_{s}"
        if name in done: continue
        c, w, b = G.gen(M, N, 7919 * M + 104729 * N + s)
        full = G.solve(c, w, b, 900)
        rec = dict(name=name, seed=s, set="cal" if s < 220 else "tgt", status=full["status"], opt=full["obj"], gap=full["gap"], sec=full["sec"])
        if full["status"] == 0 and full["gap"] <= 1e-9:
            rec.update(lp=G.lp_bound(c, w, b), dual1=G.solve(c, w, b, 1)["dual"], dual10=G.solve(c, w, b, 10)["dual"])
            np.savez(f"{OUT}/{name}.npz", c=c, w=w, b=b)
        fh.write(json.dumps(rec) + "\n"); fh.flush(); print(rec, flush=True)

idx = [json.loads(l) for l in open(idx_p)]
done = {json.loads(l)["name"] for l in open(run_p)} if os.path.exists(run_p) else set()
with open(run_p, "a") as fh:
    for rec in idx:
        if rec.get("lp") is None or rec["name"] in done: continue
        z = np.load(f"{OUT}/{rec['name']}.npz"); c, w, b = z["c"], z["w"], z["b"]; t0 = time.time()
        ls_vals = [float(RN.run(c, w, b, s)[0]) for s in range(RUNS)]
        ils_vals = [ils(c, w, b, s) for s in range(RUNS)]
        for v in (ls_vals, ils_vals):
            assert np.nanmin(v) >= rec["opt"] - 1e-6, rec["name"]
        assert rec["lp"] <= rec["opt"] + 1e-6 and rec["dual1"] <= rec["opt"] + 1e-6 and rec["dual10"] <= rec["opt"] + 1e-6, rec["name"]
        fh.write(json.dumps(dict(name=rec["name"], set=rec["set"], opt=rec["opt"], lp=rec["lp"], dual1=rec["dual1"], dual10=rec["dual10"],
                                 ls=ls_vals, ils=ils_vals, sec=round(time.time() - t0, 1))) + "\n"); fh.flush()
        print(rec["name"], rec["opt"], min(ls_vals), np.median(ls_vals), min(ils_vals), np.median(ils_vals), round(time.time() - t0, 1), flush=True)
print("done")
