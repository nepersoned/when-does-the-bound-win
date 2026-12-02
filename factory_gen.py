"""Generate factory attempts for v2.

One attempt = one run of a randomized heuristic with a fixed budget and its own seed; value = final makespan.
The heuristics never read the optimum files. Cheap lower bounds are computed separately.

  python -I factory_gen.py rcpsp <j30_dir> <out.jsonl> [runs] [workers]
  python -I factory_gen.py jsp   <instances_json_dir> <out.jsonl> [runs] [workers]
"""
import json, os, random, sys, time
from multiprocessing import Pool

# ------------------------------------------------------------------ RCPSP (PSPLIB .sm)
def read_sm(path):
    lines = open(path).read().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("PRECEDENCE RELATIONS"))
    succ = []
    k = i + 2
    while not lines[k].startswith("*"):
        p = lines[k].split()
        succ.append([int(x) - 1 for x in p[3:]])
        k += 1
    n = len(succ)
    i = next(k for k, l in enumerate(lines) if l.startswith("REQUESTS/DURATIONS"))
    dur, req = [], []
    for l in lines[i + 3:i + 3 + n]:
        p = l.split()
        dur.append(int(p[2])); req.append([int(x) for x in p[3:]])
    i = next(k for k, l in enumerate(lines) if l.startswith("RESOURCEAVAILABILITIES"))
    cap = [int(x) for x in lines[i + 2].split()]
    pred = [[] for _ in range(n)]
    for a in range(n):
        for b in succ[a]:
            pred[b].append(a)
    return dict(n=n, succ=succ, pred=pred, dur=dur, req=req, cap=cap)


def topo(inst):
    n, pred = inst["n"], inst["pred"]
    indeg = [len(p) for p in pred]; order = [j for j in range(n) if indeg[j] == 0]; out = []
    while order:
        j = order.pop(); out.append(j)
        for s in inst["succ"][j]:
            indeg[s] -= 1
            if indeg[s] == 0:
                order.append(s)
    return out


def rcpsp_lb(inst):
    """max(critical path, resource energy bound). Both are cheap and valid."""
    es = [0] * inst["n"]
    for j in topo(inst):
        for s in inst["succ"][j]:
            es[s] = max(es[s], es[j] + inst["dur"][j])
    cp = max(es[j] + inst["dur"][j] for j in range(inst["n"]))
    energy = max(-(-sum(inst["dur"][j] * inst["req"][j][r] for j in range(inst["n"])) // c)
                 for r, c in enumerate(inst["cap"]) if c > 0)
    return max(cp, energy), cp


def serial_sgs(inst, order, horizon):
    n, dur, req, cap = inst["n"], inst["dur"], inst["req"], inst["cap"]
    R = len(cap)
    use = [[0] * R for _ in range(horizon + 1)]
    start = [0] * n
    for j in order:
        t = max((start[p] + dur[p] for p in inst["pred"][j]), default=0)
        while True:
            if all(use[u][r] + req[j][r] <= cap[r] for u in range(t, t + dur[j]) for r in range(R)):
                break
            t += 1
        start[j] = t
        for u in range(t, t + dur[j]):
            for r in range(R):
                use[u][r] += req[j][r]
    return start


def precedence_feasible_order(inst, prio, rnd):
    """Sample an activity list: repeatedly pick an eligible activity, biased towards low priority value."""
    n = inst["n"]; done = [False] * n; left = [len(p) for p in inst["pred"]]
    elig = [j for j in range(n) if left[j] == 0]; order = []
    while elig:
        w = [1.0 / (1.0 + prio[j]) for j in elig]
        j = rnd.choices(elig, weights=w)[0]
        elig.remove(j); order.append(j); done[j] = True
        for s in inst["succ"][j]:
            left[s] -= 1
            if left[s] == 0:
                elig.append(s)
    return order


def rcpsp_run(inst, seed, iters=12):
    """Biased random sampling (latest-finish priority) + one forward-backward improvement per sample."""
    rnd = random.Random(seed)
    n, dur = inst["n"], inst["dur"]
    horizon = sum(dur) + 1
    lf = [0] * n  # latest finish w.r.t. critical path length
    order_t = topo(inst)
    T = 0
    es = [0] * n
    for j in order_t:
        for s in inst["succ"][j]:
            es[s] = max(es[s], es[j] + dur[j])
    T = max(es[j] + dur[j] for j in range(n))
    lf = [T] * n
    for j in reversed(order_t):
        for s in inst["succ"][j]:
            lf[j] = min(lf[j], lf[s] - dur[s])
    best = None
    for _ in range(iters):
        prio = [lf[j] + rnd.random() * 0.5 * T for j in range(n)]
        order = precedence_feasible_order(inst, prio, rnd)
        st = serial_sgs(inst, order, horizon)
        ms = max(st[j] + dur[j] for j in range(n))
        # forward-backward improvement: right-justify by latest finish, then left-justify by start
        back = sorted(range(n), key=lambda j: -(st[j] + dur[j]))
        rev = dict(inst); rev["pred"], rev["succ"] = inst["succ"], inst["pred"]
        st_b = serial_sgs(rev, back, horizon)
        fin_b = [st_b[j] + dur[j] for j in range(n)]
        fwd = sorted(range(n), key=lambda j: -fin_b[j])
        st2 = serial_sgs(inst, fwd, horizon)
        ms = min(ms, max(st2[j] + dur[j] for j in range(n)))
        best = ms if best is None else min(best, ms)
    return best


# ------------------------------------------------------------------ JSP (ScheduleOpt JSON)
def read_jsp(path):
    d = json.load(open(path))
    jobs = {}
    for o in d["operations"]:
        jobs.setdefault(o["job"], []).append((o["step"], o["machine"], o["duration"]))
    J = [[(m, p) for _, m, p in sorted(v)] for _, v in sorted(jobs.items())]
    return dict(name=d["instance"], jobs=J, M=d["machines"])


def jsp_lb(inst):
    load = {}
    for job in inst["jobs"]:
        for m, p in job:
            load[m] = load.get(m, 0) + p
    return max(max(load.values()), max(sum(p for _, p in job) for job in inst["jobs"]))


def jsp_makespan(inst, seqs):
    """Longest path for machine sequences; returns (makespan, start times) or (None, None) if cyclic."""
    jobs = inst["jobs"]
    nxt_on_m = {}
    for m, seq in seqs.items():
        for a, b in zip(seq, seq[1:]):
            nxt_on_m[a] = b
    indeg = {}
    for j, job in enumerate(jobs):
        for k in range(len(job)):
            indeg[(j, k)] = (1 if k > 0 else 0)
    for b in nxt_on_m.values():
        indeg[b] += 1
    start = {o: 0 for o in indeg}
    stack = [o for o, d in indeg.items() if d == 0]; seen = 0
    while stack:
        o = stack.pop(); seen += 1
        j, k = o; fin = start[o] + jobs[j][k][1]
        for s in ([(j, k + 1)] if k + 1 < len(jobs[j]) else []) + ([nxt_on_m[o]] if o in nxt_on_m else []):
            start[s] = max(start[s], fin); indeg[s] -= 1
            if indeg[s] == 0:
                stack.append(s)
    if seen < len(indeg):
        return None, None
    return max(start[(j, k)] + jobs[j][k][1] for j, job in enumerate(jobs) for k in range(len(job))), start


def gt_random(inst, rnd):
    """Giffler-Thompson active schedule with random choice in the conflict set."""
    jobs = inst["jobs"]; nj = len(jobs)
    nextk = [0] * nj; jr = [0] * nj; mr = {}; seqs = {}
    remaining = sum(len(j) for j in jobs)
    while remaining:
        cand = [(j, nextk[j]) for j in range(nj) if nextk[j] < len(jobs[j])]
        ect = {o: max(jr[o[0]], mr.get(jobs[o[0]][o[1]][0], 0)) + jobs[o[0]][o[1]][1] for o in cand}
        o_star = min(cand, key=lambda o: ect[o]); m_star = jobs[o_star[0]][o_star[1]][0]
        conflict = [o for o in cand if jobs[o[0]][o[1]][0] == m_star
                    and max(jr[o[0]], mr.get(m_star, 0)) < ect[o_star]] or [o_star]  # zero-duration ops can empty it
        j, k = rnd.choice(conflict)
        m, p = jobs[j][k]
        s = max(jr[j], mr.get(m, 0)); jr[j] = mr[m] = s + p
        seqs.setdefault(m, []).append((j, k)); nextk[j] += 1; remaining -= 1
    return seqs


def jsp_run(inst, seed, starts=4, steps=300):
    """Random GT starts + hill climbing with adjacent swaps on the machine sequences."""
    rnd = random.Random(seed); best = None
    for _ in range(starts):
        seqs = gt_random(inst, rnd)
        cur, _ = jsp_makespan(inst, seqs)
        ms_keys = list(seqs)
        for _ in range(steps):
            m = rnd.choice(ms_keys); seq = seqs[m]
            if len(seq) < 2:
                continue
            i = rnd.randrange(len(seq) - 1)
            seq[i], seq[i + 1] = seq[i + 1], seq[i]
            val, _ = jsp_makespan(inst, seqs)
            if val is not None and val <= cur:
                cur = val
            else:
                seq[i], seq[i + 1] = seq[i + 1], seq[i]
        best = cur if best is None else min(best, cur)
    return best


def jsp_heads_tails(inst, seqs):
    """Heads (earliest starts) and tails (longest path after the operation, excluding it)."""
    jobs = inst["jobs"]
    ms, head = jsp_makespan(inst, seqs)
    if ms is None:
        return None, None, None
    nxt_m, prev_m = {}, {}
    for m, seq in seqs.items():
        for a, b in zip(seq, seq[1:]):
            nxt_m[a] = b; prev_m[b] = a
    order = sorted(head, key=lambda o: -head[o])  # reverse topological by head
    tail = {}
    for o in order:
        j, k = o
        best = 0
        for s in ([(j, k + 1)] if k + 1 < len(jobs[j]) else []) + ([nxt_m[o]] if o in nxt_m else []):
            best = max(best, tail[s] + jobs[s[0]][s[1]][1])
        tail[o] = best
    return ms, head, tail


def jsp_run2(inst, seed, evals=1500):
    """Iterated local search: GT random start, steepest descent over swaps of adjacent critical
    operations on a machine (N1 on the critical path), random-swap kicks when stuck. Value = best makespan."""
    rnd = random.Random(seed)
    jobs = inst["jobs"]
    seqs = gt_random(inst, rnd)
    cur, head, tail = jsp_heads_tails(inst, seqs)
    best = cur; used = 1
    while used < evals:
        cands = []
        for m, seq in seqs.items():
            for i in range(len(seq) - 1):
                a, b = seq[i], seq[i + 1]
                pa = jobs[a[0]][a[1]][1]
                if (head[a] + pa + tail[a] == cur and head[b] + jobs[b[0]][b[1]][1] + tail[b] == cur
                        and head[a] + pa == head[b]):
                    cands.append((m, i))
        rnd.shuffle(cands)
        improved = False
        for m, i in cands:
            seq = seqs[m]
            seq[i], seq[i + 1] = seq[i + 1], seq[i]
            val, h2, t2 = jsp_heads_tails(inst, seqs); used += 1
            if val is not None and val < cur:
                cur, head, tail = val, h2, t2; improved = True
                break
            seq[i], seq[i + 1] = seq[i + 1], seq[i]
            if used >= evals:
                break
        best = min(best, cur)
        if not improved:  # kick: a few random adjacent swaps, keep only feasible results
            for _ in range(3):
                m = rnd.choice(list(seqs)); seq = seqs[m]
                if len(seq) > 1:
                    i = rnd.randrange(len(seq) - 1)
                    seq[i], seq[i + 1] = seq[i + 1], seq[i]
                    if jsp_makespan(inst, seqs)[0] is None:
                        seq[i], seq[i + 1] = seq[i + 1], seq[i]
            cur, head, tail = jsp_heads_tails(inst, seqs); used += 1
    return best


# ------------------------------------------------------------------ driver
def job(args):
    kind, path, runs = args
    t0 = time.time()
    if kind == "rcpsp":
        inst = read_sm(path); lb, cp = rcpsp_lb(inst)
        vals = [rcpsp_run(inst, seed) for seed in range(runs)]
        rec = dict(instance=os.path.basename(path)[:-3], lb=lb, lb_cp=cp)
    else:
        inst = read_jsp(path); lb = jsp_lb(inst)
        vals = [jsp_run2(inst, seed) for seed in range(runs)]
        rec = dict(instance=inst["name"], lb=lb, jobs=len(inst["jobs"]), machines=inst["M"])
    rec.update(values=vals, seconds=round(time.time() - t0, 2), runs=runs)
    return rec


if __name__ == "__main__":
    kind, src, out = sys.argv[1:4]
    runs = int(sys.argv[4]) if len(sys.argv) > 4 else 50
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else os.cpu_count()
    ext = ".sm" if kind == "rcpsp" else ".json"
    files = sorted(os.path.join(src, f) for f in os.listdir(src) if f.endswith(ext))
    if len(sys.argv) > 6:
        files = files[: int(sys.argv[6])]
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["instance"] for l in open(out)}
    todo = [(kind, f, runs) for f in files
            if os.path.basename(f).rsplit(".", 1)[0] not in done]
    with Pool(workers) as pool, open(out, "a") as fh:
        for rec in pool.imap_unordered(job, todo):
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(rec["instance"], rec["lb"], min(rec["values"]), rec["seconds"], flush=True)
