"""W9: strong heuristic (CP-SAT incumbents) with the one-machine bound on the 32 hard job shops.
Also: within-large 20% splits for the TSP rows of Table 8 (calibrate and evaluate on large instances only).
  python -I eval_w9.py
"""
import os, json, zlib, importlib.util
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
V1 = _load("floor_v1"); W6 = _load("eval_w6")
import numpy as np, pandas as pd, torch

m1 = V1.FloorNet(); m1.load_state_dict(torch.load(os.path.join(HERE, "model_v1b.pt"))); m1.eval()
CS = np.round(np.linspace(0, 1, 101), 3); REPS = 200; C588 = 0.588
rng = np.random.default_rng(99)


def errs(v, L, LB, k, tid):
    H = float(np.median(v) - L)
    if H <= 0: return None
    r = np.random.default_rng(zlib.crc32(tid.encode()) + 9 + k)
    y = v[np.argsort(r.random((REPS, len(v))), 1)[:, :k]]; m = y.min(1)
    free = np.minimum(V1.nn_floor(m1, y)[:, 1], m) if k >= 5 else m
    e = lambda x: float(np.median(np.abs(np.minimum(np.maximum(x, LB), m) - L) / H))
    return dict(H=H, Hpct=H / L * 100, gamma=(L - LB) / H, bound=e(np.full(REPS, LB)), min=e(m), E5=e(LB + C588 * (m - LB)), E8=e(free),
                blend=np.array([e(LB + c * (m - LB)) for c in CS]))


def ci(x):
    x = np.asarray(x); i = rng.integers(0, len(x), (4000, len(x))); return np.percentile(np.median(x[i], 1), [2.5, 97.5])


hi = pd.read_csv(os.path.join(HERE, "results_w6", "hard_index.csv")).set_index("inst")
runs = {json.loads(l)["instance"]: json.loads(l) for l in open(os.path.join(HERE, "results_w7", "cpsat_runs.jsonl"))}
print("=== W9: CP-SAT incumbents as runs, one-machine bound, 32 hard JSP")
for k in (5, 10):
    T = []
    for name, r in runs.items():
        v = np.array(r["values"], float); L = float(hi.loc[name, "opt"]); LB = float(hi.loc[name, "lb_strong"])
        e = errs(v, L, LB, k, "w9_" + name)
        if e: T.append(e)
    n = len(T); B = lambda key: np.array([t[key] for t in T])
    print(f"k={k}: tasks with H>0 {n} of {len(runs)}; median H {np.median(B('Hpct')):.2f}% of L; median gamma {np.median(B('gamma')):.3f}; gamma*_min {np.median(B('min')):.3f}")
    ci_t = int(np.where(CS == 0.09)[0][0])
    loo = np.array([T[i]["blend"][int(np.argmin(np.median(np.stack([T[j]['blend'] for j in range(n) if j != i]), 0)))] for i in range(n)])
    c_loo = np.median([CS[int(np.argmin(np.median(np.stack([T[j]['blend'] for j in range(n) if j != i]), 0)))] for i in range(n)])
    tr = B("blend")[:, ci_t]
    rows = {"bound": B("bound"), "min": B("min"), "E5": B("E5"), "E8": B("E8"), "transfer c=0.09": tr, f"LOO (c~{c_loo:.2f})": loo}
    for name_, x in rows.items():
        g = B("bound") - x; lo, hi_ = ci(g)
        print(f"  {name_:18s} median err {np.median(x):.3f}  | gain vs bound: median paired {np.median(g):+.3f} [{lo:+.3f},{hi_:+.3f}]")
    for name_ in ("E5", "E8"):
        g = B(name_) - loo; lo, hi_ = ci(g); print(f"  LOO vs {name_}: median paired {np.median(g):+.3f} [{lo:+.3f},{hi_:+.3f}]")
    sp = []
    for _ in range(200):
        p = rng.permutation(n); nc = max(1, round(0.2 * n)); cal, te = p[:nc], p[nc:]
        c_i = int(np.argmin(np.median(np.stack([T[j]["blend"] for j in cal]), 0)))
        sp.append((CS[c_i], np.median([T[j]["blend"][c_i] for j in te]), np.median([T[j]["bound"] for j in te]), np.median([T[j]["E5"] for j in te]),
                   np.median([T[j]["bound"] - T[j]["blend"][c_i] for j in te])))
    sp = np.array(sp)
    print(f"  20% splits: c {np.median(sp[:,0]):.2f}, blend {np.median(sp[:,1]):.3f}, bound {np.median(sp[:,2]):.3f}, E5 {np.median(sp[:,3]):.3f}, "
          f"median paired gain {np.median(sp[:,4]):+.3f}, middle 95% of splits {np.percentile(sp[:,4],[2.5,97.5]).round(3)}")

print("\n=== TSP: 20% splits within the large instances only (calibrate and evaluate on n > 150)")
for label, path in (("2-opt", "./data/tsp_runs.jsonl"), ("ILS", "./data/tsp_ils_runs.jsonl")):
    for bname, key in (("1-tree", "lb_weak"), ("Held-Karp", "lb_hk")):
        T = []
        for r in map(json.loads, open(path)):
            if r["n"] <= 150: continue
            e = W6.task_errors(np.array(r["values"], float), "tsp_" + r["instance"], float(r["opt"]), {"b": r[key]})
            if e: T.append(e["b"])
        n = len(T); sp = []
        for _ in range(200):
            p = rng.permutation(n); nc = max(1, round(0.2 * n)); cal, te = p[:nc], p[nc:]
            c_i = int(np.argmin(np.median(np.stack([T[j]["blend"] for j in cal]), 0)))
            sp.append((W6.CS[c_i], np.median([T[j]["blend"][c_i] for j in te]), np.median([T[j]["E2"] for j in te]), np.median([T[j]["E5"] for j in te]),
                       np.median([T[j]["E2"] - T[j]["blend"][c_i] for j in te])))
        sp = np.array(sp)
        print(f"{label} {bname}: n={n}  c {np.median(sp[:,0]):.2f}, blend {np.median(sp[:,1]):.3f}, bound {np.median(sp[:,2]):.3f}, E5 {np.median(sp[:,3]):.3f}, "
              f"median paired gain {np.median(sp[:,4]):+.3f}, middle 95% {np.percentile(sp[:,4],[2.5,97.5]).round(3)}")
