"""Capacitated facility location instances, generator of Cornuejols, Sridharan and Thizy (1991) as implemented in
Gasse et al. (2019) / Ecole (CapacitatedFacilityLocationGenerator): customers and facilities uniform in the unit square,
demands U{5..35}, capacities U{10..160} rescaled so that total capacity = ratio x total demand, fixed costs
U{100..110} sqrt(capacity) + U{0..90}, transport cost = 10 x distance x demand. Writes MPS (HiGHS) and solves for the optimum.
  python -I -u cfl_gen.py pilot <n_customers> <n_facilities>
  python -I -u cfl_gen.py build <n_customers> <n_facilities> <n_instances>
"""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool

D = "./data/cfl"; os.makedirs(D + "/mps", exist_ok=True); RATIO = 5.0


def gen(seed, nc, nf):
    r = np.random.default_rng(seed)
    cx, cy = r.random(nc), r.random(nc); fx, fy = r.random(nf), r.random(nf)
    dem = r.integers(5, 36, nc).astype(float); cap = r.integers(10, 161, nf).astype(float)
    fixed = (r.integers(100, 111, nf) * np.sqrt(cap) + r.integers(0, 91, nf)).astype(int).astype(float)
    cap = np.floor(cap * RATIO * dem.sum() / cap.sum())
    trans = np.sqrt((cx[:, None] - fx[None, :]) ** 2 + (cy[:, None] - fy[None, :]) ** 2) * 10 * dem[:, None]
    return dem, cap, fixed, trans


def write_mps(name, dem, cap, fixed, trans):
    import highspy
    nc, nf = trans.shape; h = highspy.Highs(); h.setOptionValue("output_flag", False); inf = highspy.kHighsInf
    # variables: x_ij (continuous, nc*nf) then y_j (binary)
    nx = nc * nf
    for _ in range(nx): h.addVar(0, 1)
    for _ in range(nf): h.addVar(0, 1)
    cost = np.concatenate([trans.ravel(), fixed]); idx_all = np.arange(nx + nf, dtype=np.int32)
    h.changeColsCost(nx + nf, idx_all, cost)
    yidx = np.arange(nx, nx + nf, dtype=np.int32)
    h.changeColsIntegrality(nf, yidx, np.array([highspy.HighsVarType.kInteger] * nf))
    X = lambda i, j: i * nf + j
    for i in range(nc):                                   # demand satisfied
        idx = np.array([X(i, j) for j in range(nf)], dtype=np.int32); h.addRow(1.0, 1.0, nf, idx, np.ones(nf))
    for j in range(nf):                                   # capacity
        idx = np.array([X(i, j) for i in range(nc)] + [nx + j], dtype=np.int32)
        h.addRow(-inf, 0.0, nc + 1, idx, np.concatenate([dem, [-cap[j]]]))
    h.addRow(dem.sum(), inf, nf, yidx, cap)               # total capacity
    for i in range(nc):                                   # tightening x_ij <= y_j
        for j in range(nf):
            h.addRow(-inf, 0.0, 2, np.array([X(i, j), nx + j], dtype=np.int32), np.array([1.0, -1.0]))
    h.writeModel(f"{D}/mps/{name}.mps")


def solve(name, limit, seed=0):
    import highspy
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.readModel(f"{D}/mps/{name}.mps")
    h.setOptionValue("threads", 1); h.setOptionValue("time_limit", float(limit)); h.setOptionValue("random_seed", seed)
    t0 = time.time(); h.run(); info = h.getInfo(); ok = info.primal_solution_status == 2
    return dict(status=h.modelStatusToString(h.getModelStatus()), obj=info.objective_function_value if ok else None,
                dual=info.mip_dual_bound, sec=round(time.time() - t0, 1))


def job(a):
    seed, nc, nf = a; name = f"cfl_{nc}x{nf}_{seed}"
    write_mps(name, *gen(seed, nc, nf))
    q = [solve(name, 1.0, s)["obj"] for s in range(4)]; q5 = [solve(name, 5.0, s)["obj"] for s in range(2)]
    full = solve(name, 900.0)
    return dict(seed=seed, name=name, opt=full["obj"] if full["status"] == "Optimal" else None, full_status=full["status"],
                full_sec=full["sec"], runs1=q, runs5=q5)


if __name__ == "__main__":
    mode, nc, nf = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    seeds = list(range(900, 903)) if mode == "pilot" else list(range(int(sys.argv[4])))
    out = D + (f"/pilot_{nc}x{nf}.jsonl" if mode == "pilot" else "/index.jsonl")
    with Pool(6) as p, open(out, "w") as fh:
        for r in p.imap_unordered(job, [(s, nc, nf) for s in seeds]):
            fh.write(json.dumps(r) + "\n"); fh.flush(); print(r, flush=True)
