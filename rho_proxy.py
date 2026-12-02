"""Observable proxy for rho (reviewer request after v11). EXPLORATION on the existing transfer pairs of Table 6 (post hoc).
Proxy per draw of k runs y with minimum m and lower bound LB:  R = (m - LB) / (median(y) - m)  (needs no optimum).
Per set: median over instances of the per-instance median R.  True rho per instance: gamma / gamma*_min (needs L).
Compares, for each calibration -> target pair, the global transferred weight with an R-matched weight: for each draw on a
target instance, c is chosen on the NN calibration instances whose R is nearest (in log) to the draw's R.
  python -I rho_proxy.py [explore|gapnew]
"""
import os, sys, json, zlib, importlib.util
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np, pandas as pd, torch
def _load(name):
    sp = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
V1 = _load("floor_v1")
M1 = V1.FloorNet(); M1.load_state_dict(torch.load(os.path.join(HERE, "model_v1b.pt"))); M1.eval()

LOC = "./data"; DATA = LOC + "/processed"
K, REPS, C588, NN = 10, 200, 0.588, 5
CS = np.round(np.linspace(0, 1, 101), 3)
rng = np.random.default_rng(2027)


def draws(v, tid):
    r = np.random.default_rng(zlib.crc32(tid.encode()) + 31)
    return v[np.argsort(r.random((REPS, len(v))), 1)[:, :K]]


def inst(v, tid, L, LB):
    """per-instance record: draws, errors on the c grid (median over draws), proxy R per draw."""
    v = np.asarray(v, float); H = float(np.median(v) - L)
    if H <= 0: return None
    y = draws(v, tid); m = y.min(1); med = np.median(y, 1)
    est = LB + CS[:, None] * (m - LB)[None, :]                       # (C, REPS)
    err = np.abs(np.minimum(np.maximum(est, LB), m[None, :]) - L) / H
    spread = np.maximum(med - m, 1e-9 * max(1.0, abs(L)))
    R = (m - LB) / spread
    free = np.minimum(V1.nn_floor(M1, y)[:, 1], m)                   # bound-free E8 estimate (unclipped below LB)
    rh = np.clip((free - LB) / np.maximum(m - free, 1e-9 * max(1.0, abs(L))), -1, 1e3)   # rho-hat: bound gap / run gap, both from E8
    bl = V1.baselines(y); eps = 1e-9 * max(1.0, abs(L))
    rhc = np.clip((np.minimum(bl['cooke'], m) - LB) / np.maximum(m - np.minimum(bl['cooke'], m), eps), -1, 1e3)   # same with Cooke
    rhs = np.clip((np.minimum(bl['spacing'], m) - LB) / np.maximum(m - np.minimum(bl['spacing'], m), eps), -1, 1e3)  # same with spacing E3
    return dict(tid=tid, L=L, LB=LB, H=H, m=m, err=err, R=R, Rmed=float(np.median(R)), E8err=float(np.median(np.abs(np.maximum(free, LB) - L) / H)), rh=rh, rhmed=float(np.median(rh)), rhcmed=float(np.median(rhc)), rhsmed=float(np.median(rhs)),
                gamma=(L - LB) / H, gmin=float(np.median((m - L) / H)), blend=np.median(err, 1))


def rho(x): return x["gamma"] / max(x["gmin"], 1e-9) if x["gmin"] > 0 else np.inf


def boot(x):
    x = np.asarray(x); i = rng.integers(0, len(x), (1000, len(x)))
    return np.percentile(np.median(x[i], 1), [2.5, 97.5])


def evaluate(cal, tgt):
    cidx = int(np.argmin(np.median(np.stack([c["blend"] for c in cal]), 0)))
    e5 = int(np.argmin(np.abs(CS - C588))); out = {}
    out["c"] = float(CS[cidx])
    out["bound"] = [t["err"][0][0] * 0 + t["gamma"] for t in tgt]
    out["E5"] = [float(np.median(np.abs(np.minimum(np.maximum(t["LB"] + C588 * (t["m"] - t["LB"]), t["LB"]), t["m"]) - t["L"]) / t["H"])) for t in tgt]
    out["transfer"] = [float(t["blend"][cidx]) for t in tgt]
    # R-matched: per target draw, c chosen on the NN calibration instances nearest in log R
    logRc = np.log(np.maximum([c["Rmed"] for c in cal], 1e-6)); B = np.stack([c["blend"] for c in cal])
    match = []
    for t in tgt:
        lr = np.log(np.maximum(t["R"], 1e-6)); idx = np.argsort(np.abs(lr[:, None] - logRc[None, :]), 1)[:, :NN]
        ci = np.argmin(np.median(B[idx], 1), 1)                       # (REPS,)
        match.append(float(np.median(t["err"][ci, np.arange(REPS)])))
    out["matched"] = match
    return out


# ---------------- loaders ----------------
def jsp_small(bound):
    sm = pd.read_csv(os.path.join(DATA, "index_factory_lp.csv")).query("family == 'jsp'")
    cps = pd.read_csv(os.path.join(HERE, "results_w5", "cpsat.csv")).set_index("task_id"); out = []
    for t in sm.itertuples():
        v = np.load(os.path.join(DATA, "factory_tasks", t.task_id + ".npy")).astype(float)
        LB = {"weak": t.lb, "strong": t.lb_strong, "cpsat10": cps.loc[t.task_id, "cp10_lb"]}[bound]
        x = inst(v, t.task_id, float(t.opt), float(LB)); out += [x] if x else []
    return out


def jsp_hard(bound, runs="ils"):
    hi = pd.read_csv(os.path.join(HERE, "results_w6", "hard_index.csv"))
    cp = {json.loads(l)["instance"]: json.loads(l)["values"] for l in open(os.path.join(HERE, "results_w7", "cpsat_runs.jsonl"))}
    out = []
    for t in hi.itertuples():
        v = np.load(os.path.join(HERE, "results_w6", f"hard_{t.inst}.npy")) if runs == "ils" else np.array(cp[t.inst], float)
        LB = {"weak": t.lb, "strong": t.lb_strong, "cpsat10": t.cp10_lb}[bound]
        x = inst(v, t.task_id + runs, float(t.opt), float(LB)); out += [x] if x else []
    return out


def tsp(bound, runs="2opt"):
    f = LOC + ("/tsp_runs.jsonl" if runs == "2opt" else "/tsp_ils_runs.jsonl"); sm, lg = [], []
    for l in open(f):
        r = json.loads(l); LB = r["lb_weak"] if bound == "weak" else r["lb_hk"]
        x = inst(r["values"], "tsp_" + runs + r["instance"], float(r["opt"]), float(LB))
        if x: (sm if r["n"] <= 150 else lg).append(x)
    return sm, lg


def gap(bound, path=LOC + "/gap/runs.jsonl", tags=("small", "large")):
    out = {t: [] for t in tags}
    for l in open(path):
        r = json.loads(l)
        if r["tag"] not in out: continue
        LB = float(np.ceil(r["lp" if bound == "lp" else "dual10"] - 1e-6))
        x = inst(r["values"], "gap_" + r["name"], float(r["opt"]), LB); out[r["tag"]] += [x] if x else []
    return out


def report(name, cal, tgt):
    o = evaluate(cal, tgt)
    rc = np.median([c["Rmed"] for c in cal]); rt = np.median([t["Rmed"] for t in tgt])
    hc = np.median([c["rhmed"] for c in cal]); ht = np.median([t["rhmed"] for t in tgt])
    cc_ = np.median([c["rhcmed"] for c in cal]); ct_ = np.median([t["rhcmed"] for t in tgt])
    sc_ = np.median([c["rhsmed"] for c in cal]); st_ = np.median([t["rhsmed"] for t in tgt])
    pc = np.median([rho(c) for c in cal]); pt = np.median([rho(t) for t in tgt])
    g = lambda a, b: np.array(o[a]) - np.array(o[b])
    s = (f"{name:28s} n {len(cal):2d}->{len(tgt):2d} | R {rc:6.2f} -> {rt:6.2f} (x{rt/rc:5.2f}) | rho {pc:5.2f} -> {pt:5.2f} | rho^E8 {hc:6.2f} -> {ht:6.2f} | rho^Cooke {cc_:6.2f} -> {ct_:6.2f} | rho^E3 {sc_:6.2f} -> {st_:6.2f} | c {o['c']:.2f} | "
         f"bound {np.median(o['bound']):.3f} E5 {np.median(o['E5']):.3f} transfer {np.median(o['transfer']):.3f} matched {np.median(o['matched']):.3f}")
    for a in ("transfer", "matched"):
        d = g("E5", a); lo, hi = boot(d); s += f" | {a} vs E5 {np.median(d):+.3f} [{lo:+.3f},{hi:+.3f}]"
    print(s, flush=True)
    return dict(pair=name, R_cal=rc, R_tgt=rt, rho_cal=pc, rho_tgt=pt, rhohat_cal=hc, rhohat_tgt=ht, cooke_cal=cc_, cooke_tgt=ct_, spacing_cal=sc_, spacing_tgt=st_, c=o["c"], bound=np.median(o["bound"]), E5=np.median(o["E5"]),
                transfer=np.median(o["transfer"]), matched=np.median(o["matched"]),
                gain_transfer_E5=float(np.median(g("E5", "transfer"))), gain_matched_E5=float(np.median(g("E5", "matched"))))


def explore():
    rows = []
    for b, lab in (("weak", "JSP machine load"), ("strong", "JSP one-machine"), ("cpsat10", "JSP CP-SAT 10 s")):
        rows.append(report(lab, jsp_small(b), jsp_hard(b)))
    rows.append(report("JSP one-m., CP-SAT runs", jsp_small("strong"), jsp_hard("strong", "cpsat")))
    for b, lab in (("weak", "TSP 1-tree"), ("hk", "TSP Held-Karp")):
        sm, lg = tsp(b); rows.append(report(lab, sm, lg))
    sm, lg = tsp("hk", "ils"); rows.append(report("TSP H-K, ILS runs", sm, lg))
    for b, lab in (("lp", "GAP LP"), ("dual10", "GAP HiGHS 10 s")):
        G = gap(b); rows.append(report(lab, G["small"], G["large"]))
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "results_w8", "rho_proxy_explore.csv"), index=False)


def test1():
    """."""
    from scipy.stats import spearmanr
    idx = {json.loads(l)["name"]: json.loads(l) for l in open(LOC + "/gap_rho/index.jsonl")}
    print("instances:", {n: sum(1 for r in idx.values() if r["n"] == n) for n in (20, 30, 40)},
          "solved:", {n: sum(1 for r in idx.values() if r["n"] == n and r.get("lp") is not None) for n in (20, 30, 40)})
    cells = {}
    for l in open(LOC + "/gap_rho/restarts.jsonl"):
        r = json.loads(l); v = np.array(r["values"], float); LB = float(np.ceil(r["lp"] - 1e-6))
        for rr in (1, 4, 16):
            runs = v[:50 * rr].reshape(50, rr).min(1)
            x = inst(runs, f"rho_{r['name']}_{rr}", float(r["opt"]), LB)
            cells.setdefault((r["n"], rr), []).append(x)
    info = {}
    for key, xs in sorted(cells.items()):
        T = [x for x in xs if x]
        B = np.median(np.stack([t["blend"] for t in T]), 0); ci = int(np.argmin(B))
        rh = np.median([rho(t) for t in T]); gm = np.median([t["gmin"] for t in T])
        e5 = np.median([float(t["blend"][int(np.argmin(np.abs(CS - C588)))]) for t in T])
        bnd = np.median([t["gamma"] for t in T]); mn = np.median([t["gmin"] for t in T])
        info[key] = dict(T=T, c=float(CS[ci]), rho=rh, R=np.median([t["Rmed"] for t in T]), gmin=gm, E5=e5, bound=bnd, min=mn,
                         excluded=len(xs) - len(T))
        print(f"cell n={key[0]} r={key[1]:2d}: tasks {len(T)} (H=0: {len(xs)-len(T)}), rho {rh:.2f}, gamma {bnd:.3f}, gamma*_min {gm:.3f}, "
              f"R {info[key]['R']:.2f}, best c {CS[ci]:.2f} (err {B[ci]:.3f}), E5 {e5:.3f}", flush=True)
    keys = sorted(info, key=lambda k: info[k]["rho"])
    s1 = spearmanr([info[k]["rho"] for k in keys], [info[k]["c"] for k in keys])[0]
    print(f"\nR1 Spearman(rho, c_cell) = {s1:.2f} (>= 0.8 ?) ->", "HELD" if s1 >= 0.8 else "FAILED")
    rows = []
    for kc in [k for k in info if k[0] in (20, 30)]:
        for kt in [k for k in info if k[0] == 40]:
            C, T = info[kc], info[kt]; cidx = int(np.argmin(np.abs(CS - C["c"]))); tidx = int(np.argmin(np.abs(CS - T["c"])))
            err_tr = np.median([t["blend"][cidx] for t in T["T"]]); err_best = np.median([t["blend"][tidx] for t in T["T"]])
            e5i = int(np.argmin(np.abs(CS - C588)))
            gain = np.array([t["blend"][e5i] - t["blend"][cidx] for t in T["T"]]); lo, hi = boot(gain)
            ratio = T["rho"] / C["rho"] if np.isfinite(C["rho"]) and C["rho"] > 0 else np.inf
            rR = T["R"] / C["R"]
            rows.append(dict(cal=f"{kc[0]}/r{kc[1]}", tgt=f"{kt[0]}/r{kt[1]}", rho_cal=C["rho"], rho_tgt=T["rho"], ratio=ratio,
                             mismatch=abs(np.log(ratio)) if np.isfinite(ratio) and ratio > 0 else np.inf, R_ratio=rR, R_mismatch=abs(np.log(rR)),
                             c_cal=C["c"], c_tgt=T["c"], err_transfer=err_tr, err_best=err_best, regret=err_tr - err_best,
                             gain_vs_E5=float(np.median(gain)), gain_lo=lo, gain_hi=hi))
    D = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(D.round(3).to_string(index=False))
    D.to_csv(os.path.join(HERE, "results_w8", "rho_test1.csv"), index=False)
    mm = D.mismatch.replace(np.inf, 1e6)
    s2 = spearmanr(mm, D.regret)[0]; print(f"\nR2 Spearman(mismatch, regret) = {s2:.2f} (>= 0.5 ?) ->", "HELD" if s2 >= 0.5 else "FAILED")
    near = D[D.mismatch <= np.log(1.5)]; far = D[D.mismatch > np.log(3)]
    for lab, g, ok in (("within x1.5", near, lambda v: v <= 0.05), ("beyond x3", far, lambda v: v >= 0.10)):
        if len(g) == 0: print(f"R3 {lab}: untestable (no pairs)")
        else: v = float(np.median(g.regret)); print(f"R3 {lab}: {len(g)} pairs, median regret {v:.3f} ->", "HELD" if ok(v) else "FAILED")
    s4 = spearmanr(D.R_mismatch, D.regret)[0]
    print(f"R4 |Spearman(R mismatch, regret)| = {abs(s4):.2f} vs rho {s2:.2f} ->", "HELD" if abs(s4) < s2 else "FAILED")
    bad = []
    for k, c in info.items():
        if c["rho"] <= 4:
            reg = c["E5"] - min(c["bound"], c["min"])
            print(f"R5 cell {k}: E5 regret {reg:.3f} vs 0.59 gamma*_min = {0.59 * c['gmin']:.3f}")
            if reg > 0.59 * c["gmin"] + 1e-9: bad.append(k)
    print("R5 ->", "HELD" if not bad else f"FAILED on {bad}")


def test2():
    """."""
    from scipy.stats import spearmanr
    idx = [json.loads(l) for l in open(LOC + "/gap_rho2/index.jsonl")]
    print("instances:", len(idx), "solved:", sum(1 for r in idx if r.get("lp") is not None),
          {st: sum(1 for r in idx if r["set"] == st and r.get("lp") is not None) for st in ("cal", "tgt")})
    cells = {}
    for l in open(LOC + "/gap_rho2/runs.jsonl"):
        r = json.loads(l)
        for bk in ("lp", "dual1", "dual10"):
            LB = float(np.ceil(r[bk] - 1e-6))
            for hk in ("ls", "ils"):
                x = inst(r[hk], f"r2_{r['name']}_{hk}", float(r["opt"]), LB)
                cells.setdefault((r["set"], bk, hk), []).append(x)
    info = {}
    e5i = int(np.argmin(np.abs(CS - C588)))
    for key, xs in sorted(cells.items()):
        T = [x for x in xs if x]
        B = np.median(np.stack([t["blend"] for t in T]), 0); ci = int(np.argmin(B))
        info[key] = dict(T=T, c=float(CS[ci]), rho=float(np.median([rho(t) for t in T])), gmin=float(np.median([t["gmin"] for t in T])),
                         E5=float(np.median([t["blend"][e5i] for t in T])), bound=float(np.median([t["gamma"] for t in T])),
                         exact=float(np.mean([t["gamma"] <= 1e-12 for t in T])), R=float(np.median([t["Rmed"] for t in T])))
        I = info[key]
        print(f"cell {key}: tasks {len(T)} (H=0: {len(xs)-len(T)}), rho {I['rho']:.2f}, gamma {I['bound']:.3f} (exact {I['exact']:.2f}), "
              f"gamma*_min {I['gmin']:.3f}, best c {I['c']:.2f} (err {B[ci]:.3f}), E5 {I['E5']:.3f}", flush=True)
    keys = list(info)
    fin = [k for k in keys if np.isfinite(info[k]["rho"])]
    s4 = spearmanr([info[k]["rho"] for k in keys], [info[k]["c"] for k in keys])[0]
    print(f"\nC4 Spearman(rho, c_cell) over {len(keys)} cells = {s4:.2f} (>= 0.8) ->", "HELD" if s4 >= 0.8 else "FAILED")
    rows = []
    for kc in [k for k in keys if k[0] == "cal"]:
        for kt in [k for k in keys if k[0] == "tgt"]:
            C, T = info[kc], info[kt]; cidx = int(np.argmin(np.abs(CS - C["c"]))); tidx = int(np.argmin(np.abs(CS - T["c"])))
            err_tr = np.median([t["blend"][cidx] for t in T["T"]]); err_best = np.median([t["blend"][tidx] for t in T["T"]])
            gain = np.array([t["blend"][e5i] - t["blend"][cidx] for t in T["T"]]); lo, hi = boot(gain)
            rc, rt = C["rho"], T["rho"]
            if np.isfinite(rc) and np.isfinite(rt) and rc > 0 and rt > 0: ratio = rt / rc; mm = abs(np.log(ratio))
            elif rc == rt: ratio, mm = 1.0, 0.0
            else: ratio, mm = np.inf, np.inf
            rows.append(dict(cal=f"{kc[1]}/{kc[2]}", tgt=f"{kt[1]}/{kt[2]}", same=(kc[1:] == kt[1:]), rho_cal=rc, rho_tgt=rt, ratio=ratio, mismatch=mm,
                             direction="up" if rt > rc else "down", c_cal=C["c"], c_tgt=T["c"], err_transfer=err_tr, err_best=err_best,
                             regret=err_tr - err_best, gain_vs_E5=float(np.median(gain)), gain_lo=lo, gain_hi=hi, err_E5=T["E5"], err_bound=T["bound"]))
    D = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(D.round(3).to_string(index=False)); D.to_csv(os.path.join(HERE, "results_w8", "rho_test2.csv"), index=False)
    mm = D.mismatch.replace(np.inf, 1e6)
    s1 = spearmanr(mm, D.regret)[0]; print(f"\nC1 Spearman(mismatch, regret) = {s1:.3f} (>= 0.5) ->", "HELD" if s1 >= 0.5 else "FAILED")
    for d in ("up", "down"):
        g = D[D.direction == d]
        if len(g) < 5: print(f"C2 {d}: untestable ({len(g)} pairs)"); continue
        sd = spearmanr(g.mismatch.replace(np.inf, 1e6), g.regret)[0]
        print(f"C2 {d}: {len(g)} pairs, Spearman {sd:.3f} ->", "HELD" if sd >= 0.5 else "FAILED")
    near = D[D.mismatch <= np.log(1.5)]; far = D[D.mismatch > np.log(3)]
    for lab, g, ok in (("within x1.5", near, lambda v: v <= 0.05), ("beyond x3", far, lambda v: v >= 0.10)):
        if len(g) == 0: print(f"C3 {lab}: untestable (no pairs)")
        else: v = float(np.median(g.regret)); print(f"C3 {lab}: {len(g)} pairs, median regret {v:.3f} ->", "HELD" if ok(v) else "FAILED")
    bad = []
    for k, c in info.items():
        if c["rho"] <= 4:
            reg = c["E5"] - min(c["bound"], c["gmin"])
            if reg > 0.59 * c["gmin"] + 1e-9: bad.append((k, round(reg, 3), round(0.59 * c["gmin"], 3)))
    print("C5 ->", "HELD" if not bad else f"FAILED on {bad}", "| cells with rho <= 4:", sum(1 for c in info.values() if c["rho"] <= 4))
    m6 = D[D.same]; print("C6 matched-type regrets:", m6.regret.round(3).tolist(), "->", "HELD" if (m6.regret <= 0.03).all() else "FAILED")


if __name__ == "__main__":
    {"explore": explore, "test1": test1, "test2": test2}[sys.argv[1] if len(sys.argv) > 1 else "explore"]()
