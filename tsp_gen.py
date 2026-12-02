"""TSP test bed. EUC_2D TSPLIB instances with 50 <= n <= 1000.
Per instance: 50 runs of random-start 2-opt + Or-opt (10-NN candidate lists, first improvement), the 1-tree bound
(best of 10 special nodes) and the Held-Karp bound (subgradient, 300 iterations, upper bound from a nearest-neighbour
tour, never the optimum). Output: data/tsp_runs.jsonl, one line per instance.
  python -I tsp_gen.py [workers]
"""
import os, sys, gzip, json, math, time
import numpy as np
from numba import njit

SRC = "./data/raw/tsplib"
OUT = "./data/tsp_runs.jsonl"
RUNS, NN = 50, 10


def read_tsp(path):
    lines = gzip.open(path, "rt").read().splitlines(); hdr = {}; xy = []; inside = False
    for l in lines:
        if inside:
            if l.strip() in ("EOF", "") or not l.strip()[0].isdigit():
                if xy: break
                continue
            p = l.split(); xy.append((float(p[1]), float(p[2])))
        elif l.startswith("NODE_COORD_SECTION"):
            inside = True
        elif ":" in l:
            k, v = l.split(":", 1); hdr[k.strip()] = v.strip()
    return hdr, np.array(xy)


def dist_matrix(xy):
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    return np.floor(d + 0.5)                       # TSPLIB nint


@njit
def tour_len(t, d):
    s = 0.0
    for i in range(len(t)):
        s += d[t[i], t[(i + 1) % len(t)]]
    return s


@njit
def reverse(t, pos, i, j):
    n = len(t)
    inner = (j - i) % n + 1
    if inner * 2 > n:                              # reverse the complement instead (same tour, symmetric TSP)
        i, j = (j + 1) % n, (i - 1) % n
        inner = n - inner
    for s in range(inner // 2):
        a = (i + s) % n; b = (j - s) % n
        ta = t[a]; tb = t[b]; t[a] = tb; t[b] = ta; pos[tb] = a; pos[ta] = b


@njit
def two_opt(t, pos, d, nn):
    n = len(t); improved = True
    while improved:
        improved = False
        for ia in range(n):
            a = t[ia]
            for direction in range(2):
                if direction == 0:
                    b = t[(pos[a] + 1) % n]
                else:
                    b = t[(pos[a] - 1) % n]
                dab = d[a, b]
                for q in range(nn.shape[1]):
                    c = nn[a, q]
                    if d[a, c] >= dab: break
                    if direction == 0:
                        e = t[(pos[c] + 1) % n]
                    else:
                        e = t[(pos[c] - 1) % n]
                    if c == b or e == a: continue
                    delta = d[a, c] + d[b, e] - dab - d[c, e]
                    if delta < -1e-9:
                        if direction == 0:
                            reverse(t, pos, pos[b], pos[c])
                        else:
                            reverse(t, pos, pos[c], pos[b])
                        improved = True
                        break
                if improved: break
            if improved: break
    return t


@njit
def or_opt(t, pos, d, nn):
    n = len(t)
    for seglen in range(1, 4):
        for i in range(n):
            s0 = t[i]; sl = t[(i + seglen - 1) % n]; p = t[(i - 1) % n]; nx = t[(i + seglen) % n]
            gain = d[p, s0] + d[sl, nx] - d[p, nx]
            for end in range(2):
                x = s0 if end == 0 else sl
                for q in range(nn.shape[1]):
                    c = nn[x, q]
                    if d[x, c] >= gain: break
                    off = (pos[c] - i) % n
                    if off < seglen: continue        # c inside the segment
                    e = t[(pos[c] + 1) % n]
                    if c == p: continue
                    ins1 = d[c, s0] + d[sl, e] - d[c, e]
                    ins2 = d[c, sl] + d[s0, e] - d[c, e]
                    ins = min(ins1, ins2)
                    if ins - gain < -1e-9:
                        seg = np.empty(seglen, np.int64)
                        for s in range(seglen): seg[s] = t[(i + s) % n]
                        if ins2 < ins1: seg = seg[::-1].copy()
                        rest = np.empty(n - seglen, np.int64); r = 0
                        for s in range(n - seglen):
                            rest[r] = t[(i + seglen + s) % n]; r += 1
                        new = np.empty(n, np.int64); w = 0
                        for s in range(n - seglen):
                            new[w] = rest[s]; w += 1
                            if rest[s] == c:
                                for u in range(seglen):
                                    new[w] = seg[u]; w += 1
                        for s in range(n):
                            t[s] = new[s]; pos[new[s]] = s
                        return True
    return False


@njit
def local_search(t, d, nn):
    n = len(t); pos = np.empty(n, np.int64)
    for i in range(n): pos[t[i]] = i
    while True:
        two_opt(t, pos, d, nn)
        if not or_opt(t, pos, d, nn): break
    return tour_len(t, d)


@njit
def one_tree(d, special):
    """weight and degrees of a minimum 1-tree with the given special node (Prim on the rest)."""
    n = d.shape[0]; inT = np.zeros(n, np.bool_); key = np.full(n, 1e300); par = -np.ones(n, np.int64); deg = np.zeros(n, np.int64)
    start = 0 if special != 0 else 1; key[start] = 0.0; w = 0.0
    for _ in range(n - 1):
        u = -1; best = 1e301
        for v in range(n):
            if v != special and not inT[v] and key[v] < best: best = key[v]; u = v
        inT[u] = True; w += key[u]
        if par[u] >= 0: deg[u] += 1; deg[par[u]] += 1
        for v in range(n):
            if v != special and not inT[v] and d[u, v] < key[v]: key[v] = d[u, v]; par[v] = u
    m1 = 1e300; m2 = 1e300; i1 = -1; i2 = -1
    for v in range(n):
        if v == special: continue
        if d[special, v] < m1: m2 = m1; i2 = i1; m1 = d[special, v]; i1 = v
        elif d[special, v] < m2: m2 = d[special, v]; i2 = v
    deg[special] = 2; deg[i1] += 1; deg[i2] += 1
    return w + m1 + m2, deg


@njit
def held_karp(d, ub, iters):
    n = d.shape[0]; pi = np.zeros(n); best = -1e300; lam = 2.0; since = 0
    dd = d.copy()
    for it in range(iters):
        for i in range(n):
            for j in range(n):
                dd[i, j] = d[i, j] + pi[i] + pi[j]
        w, deg = one_tree(dd, 0)
        val = w - 2.0 * pi.sum()
        if val > best + 1e-9: best = val; since = 0
        else:
            since += 1
            if since >= 20: lam /= 2.0; since = 0
        g = deg - 2; nrm = float((g * g).sum())
        if nrm == 0: break
        step = lam * (ub - val) / nrm
        pi += step * g
    return best


def nn_tour(d):
    n = len(d); t = [0]; used = np.zeros(n, bool); used[0] = True
    for _ in range(n - 1):
        r = d[t[-1]].copy(); r[used] = np.inf; j = int(np.argmin(r)); t.append(j); used[j] = True
    return sum(d[t[i], t[(i + 1) % n]] for i in range(n))


def job(name):
    hdr, xy = read_tsp(f"{SRC}/tsp/{name}.tsp.gz"); d = dist_matrix(xy); n = len(d)
    nn = np.argsort(d + np.eye(n) * 1e18, 1)[:, :NN].astype(np.int64)
    t0 = time.time(); vals = []
    for seed in range(RUNS):
        r = np.random.default_rng(seed); t = r.permutation(n).astype(np.int64)
        vals.append(float(local_search(t, d, nn)))
    sec_runs = time.time() - t0
    lb_weak = max(one_tree(d, int(s))[0] for s in np.random.default_rng(0).choice(n, min(10, n), replace=False))
    t1 = time.time(); lb_hk = held_karp(d, nn_tour(d), 300); sec_hk = time.time() - t1
    return dict(instance=name, n=n, values=vals, lb_weak=math.ceil(lb_weak - 1e-6), lb_hk=math.ceil(lb_hk - 1e-6),
                sec_runs=round(sec_runs, 1), sec_hk=round(sec_hk, 1))


if __name__ == "__main__":
    from multiprocessing import Pool
    opt = {l.split(":")[0].strip(): int(l.split(":")[1]) for l in open(f"{SRC}/optima.txt")}
    names = []
    for f in sorted(os.listdir(f"{SRC}/tsp")):
        if not f.endswith(".tsp.gz"): continue
        hdr, _ = read_tsp(f"{SRC}/tsp/{f}") if False else (None, None)
        with gzip.open(f"{SRC}/tsp/{f}", "rt") as fh:
            head = fh.read(2000)
        n = int([l for l in head.splitlines() if l.startswith("DIMENSION")][0].split(":")[1])
        typ = [l for l in head.splitlines() if "EDGE_WEIGHT_TYPE" in l][0].split(":")[1].strip()
        name = f[:-7]
        if typ == "EUC_2D" and 50 <= n <= 1000 and name in opt and "FIXED_EDGES" not in head: names.append(name)
    if len(sys.argv) > 2: names = names[: int(sys.argv[2])]
    done = {json.loads(l)["instance"] for l in open(OUT)} if os.path.exists(OUT) else set()
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    print(len(names), "instances", flush=True)
    with open(OUT, "a") as fh:
        for rec in map(job, [x for x in names if x not in done]):
            rec["opt"] = opt[rec["instance"]]
            assert rec["lb_weak"] <= rec["opt"] and rec["lb_hk"] <= rec["opt"] <= min(rec["values"]), rec
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(rec["instance"], rec["n"], rec["opt"], min(rec["values"]), rec["lb_weak"], rec["lb_hk"], rec["sec_runs"], rec["sec_hk"], flush=True)
