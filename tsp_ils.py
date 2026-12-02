"""TSP, stronger heuristic: iterated local search = the same 2-opt/Or-opt local search
from a random tour, then 30 double-bridge kicks, each followed by the local search and accepted if not worse.
Bounds are copied from tsp_runs.jsonl (same instances). Output: data/tsp_ils_runs.jsonl.
  python -I tsp_ils.py
"""
import os, json, time, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("tg", os.path.join(HERE, "tsp_gen.py")); TG = importlib.util.module_from_spec(_s); _s.loader.exec_module(TG)
import numpy as np
from numba import njit

KICKS, RUNS = 30, 50
SRC_RUNS = "./data/tsp_runs.jsonl"
OUT = "./data/tsp_ils_runs.jsonl"


@njit
def double_bridge(t, a, b, c):
    n = len(t); new = np.empty(n, np.int64); w = 0
    for i in range(0, a): new[w] = t[i]; w += 1
    for i in range(c, n): new[w] = t[i]; w += 1
    for i in range(b, c): new[w] = t[i]; w += 1
    for i in range(a, b): new[w] = t[i]; w += 1
    return new


def ils(d, nn, seed):
    r = np.random.default_rng(seed); n = len(d)
    t = r.permutation(n).astype(np.int64); best = TG.local_search(t, d, nn); cur = t.copy(); curv = best
    for _ in range(KICKS):
        a, b, c = np.sort(r.choice(np.arange(1, n), 3, replace=False))
        cand = double_bridge(cur, a, b, c); v = TG.local_search(cand, d, nn)
        if v <= curv:
            cur, curv = cand, v
    return float(curv)


if __name__ == "__main__":
    base = [json.loads(l) for l in open(SRC_RUNS)]
    done = {json.loads(l)["instance"] for l in open(OUT)} if os.path.exists(OUT) else set()
    with open(OUT, "a") as fh:
        for b in base:
            if b["instance"] in done: continue
            hdr, xy = TG.read_tsp(f"{TG.SRC}/tsp/{b['instance']}.tsp.gz"); d = TG.dist_matrix(xy); n = len(d)
            nn = np.argsort(d + np.eye(n) * 1e18, 1)[:, :TG.NN].astype(np.int64)
            t0 = time.time(); vals = [ils(d, nn, s) for s in range(RUNS)]
            rec = dict(instance=b["instance"], n=n, opt=b["opt"], values=vals, lb_weak=b["lb_weak"], lb_hk=b["lb_hk"], sec=round(time.time() - t0, 1))
            assert rec["lb_hk"] <= rec["opt"] <= min(vals), rec["instance"]
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(b["instance"], n, b["opt"], min(vals), float(np.median(vals)), rec["sec"], flush=True)
