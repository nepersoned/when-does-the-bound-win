"""Floor predictor v1: attempts only. See .

  python -I floor_v1.py train      # synthetic only, saves model_v1.pt
  python -I floor_v1.py eval       # real test bed, writes results_v1/

Everything is minimization. A sample of k attempts y -> m = min(y), s = scale.
The network predicts quantiles of t = log(delta + EPS), delta = (m - L) / s >= 0.
"""
import math, os, sys, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-3
QS = torch.tensor([0.1, 0.5, 0.9])
KS = [5, 10, 20, 50]
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("FLOOR_DATA", "./data/processed")
rng = np.random.default_rng(0)
torch.manual_seed(0)
torch.set_num_threads(2)  # leave the laptop usable


# ---------------------------------------------------------------- normalization
def normalize(y):
    """y: (B, k) attempts. Returns sorted z (B,k), m (B,), s (B,)."""
    y = np.sort(y, axis=1)
    m = y[:, 0]
    s = np.median(y, axis=1) - m
    alt = y.mean(axis=1) - m
    s = np.where(s > 0, s, alt)
    s = np.where(s > 0, s, 1.0)
    return (y - m[:, None]) / s[:, None], m, s


# ---------------------------------------------------------------- synthetic tasks
GEN = os.environ.get("FLOOR_GEN", "v1")  # v1 = pre-registered; v1b = wider lower tail (deviation, see RESULTS_v1)
MODEL = "model_v1.pt" if GEN == "v1" else f"model_{GEN}.pt"


def sample_base(n, beta):
    """n draws of a nonnegative variable with F(x) ~ c x^beta near 0 (floor 0)."""
    if GEN == "v1b" and rng.random() < 0.35:
        # rare good region: most mass sits well above the floor, a small fraction p near it
        p = math.exp(rng.uniform(math.log(0.002), math.log(0.2)))
        near = (-np.log(rng.random(n))) ** (1 / beta)
        bulk = rng.uniform(2, 30) + rng.gamma(rng.uniform(1, 5), 1.0, n)
        return np.where(rng.random(n) < p, near, bulk)
    kind = rng.integers(4)
    if kind == 0:   # Weibull
        x = (-np.log(rng.random(n))) ** (1 / beta)
    elif kind == 1:  # Gamma
        x = rng.gamma(beta, 1.0, n)
    elif kind == 2:  # Beta, bounded upper end
        x = rng.beta(beta, rng.uniform(0.5, 5), n)
    else:           # power near floor + heavy upper tail
        x = rng.random(n) ** (1 / beta) * np.exp(rng.normal(0, 1.0, n) * (rng.random(n) < 0.3))
    if rng.random() < 0.3:  # second, worse mode
        w = rng.uniform(0.3, 0.9)
        far = rng.random(n) > w
        x = np.where(far, x + rng.uniform(0.5, 3) * np.median(x) + rng.exponential(1, n), x)
    return x


def synth_batch(B, k):
    """Returns y (B,k) and the true floor L (B,)."""
    ys, Ls = [], []
    for _ in range(B):
        beta = math.exp(rng.uniform(math.log(0.3), math.log(6)))
        if rng.random() < 0.5:   # finite table, sampled with replacement (like exhaustive tables)
            N = int(math.exp(rng.uniform(math.log(60), math.log(20000))))
            table = sample_base(N, beta)
            if rng.random() < 0.2:  # lattice
                h = np.quantile(table, rng.uniform(0.01, 0.2)) + 1e-12
                table = np.round(table / h) * h
            y = rng.choice(table, k)
            L = table.min()
        else:
            y = sample_base(k, beta)
            L = 0.0
        loc, sc = rng.normal(0, 10), math.exp(rng.normal(0, 2))
        ys.append(loc + sc * y)
        Ls.append(loc + sc * L)
    return np.array(ys), np.array(Ls)


# ---------------------------------------------------------------- model
class FloorNet(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(3, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(h + 1, h), nn.ReLU(), nn.Linear(h, 3))

    def forward(self, z):
        B, k = z.shape
        rank = torch.arange(k, dtype=z.dtype).expand(B, k) / k
        logk = torch.full((B, k), math.log(k), dtype=z.dtype)
        x = torch.stack([torch.log1p(z), rank, logk], -1)
        pooled = self.phi(x).mean(1)
        out = self.rho(torch.cat([pooled, logk[:, :1]], -1))
        inc = torch.cat([out[:, :1], F.softplus(out[:, 1:])], -1)
        return inc.cumsum(-1)  # quantiles of t, ordered


def pinball(pred, t):
    d = t[:, None] - pred
    return torch.maximum(QS * d, (QS - 1) * d).mean()


def to_t(m, s, L):
    return np.log(np.maximum((m - L) / s, 0) + EPS)


def nn_floor(model, y):
    z, m, s = normalize(y)
    with torch.no_grad():
        q = model(torch.tensor(z, dtype=torch.float32)).numpy()
    delta = np.maximum(np.exp(q) - EPS, 0)
    return m[:, None] - s[:, None] * delta  # columns: floor at q10, q50, q90 of delta


# ---------------------------------------------------------------- baselines
def baselines(y):
    ys = np.sort(y, axis=1)
    k = ys.shape[1]
    m = ys[:, 0]
    out = {"naive": m, "spacing": 2 * ys[:, 0] - ys[:, 1]}
    i = np.arange(1, k + 1)
    w = (1 - (i - 1) / k) ** k - (1 - i / k) ** k   # Cooke (1979)
    out["cooke"] = 2 * m - ys @ w
    return out


def weibull_mle(y):
    """Kept for the record: plain 3-parameter MLE (location collapses onto the minimum)."""
    from scipy.stats import weibull_min
    res = np.empty(len(y))
    for j, row in enumerate(y):
        try:
            c, loc, sc = weibull_min.fit(row)
            res[j] = min(loc, row.min())
        except Exception:
            res[j] = row.min()
    return res


def weibull_mps(y):
    """3-parameter Weibull by maximum product of spacings (Cheng & Amin 1983), which stays
    consistent in the non-regular case where the likelihood is unbounded at the minimum."""
    from scipy.optimize import minimize
    res = np.empty(len(y))
    for j, row in enumerate(y):
        x = np.sort(row); m = x[0]
        s = max(np.median(x) - m, np.mean(x) - m, 1e-12)
        def nll(p):
            c, g, lam = np.exp(p)
            loc = m - s * g
            F = 1 - np.exp(-(((x - loc) / (s * lam)) ** c))
            sp = np.diff(np.concatenate([[0.0], F, [1.0]]))
            return -np.sum(np.log(np.maximum(sp, 1e-300)))
        best = None
        for g0 in (0.05, 0.5, 3.0):
            r = minimize(nll, np.log([1.5, g0, 1.0]), method="Nelder-Mead",
                         options=dict(maxiter=400, xatol=1e-4, fatol=1e-6))
            if best is None or r.fun < best.fun:
                best = r
        res[j] = m - s * float(np.exp(best.x[1]))
    return res


def tail_exponent(v, q=0.02):
    """Rough beta from a full table: slope of log F(L+x) against log x over the lowest q of values."""
    v = np.sort(v); L = v[0]; n = len(v)
    j = np.arange(2, max(int(q * n), 6))
    x = v[j] - L
    ok = (x > 0) & np.isfinite(x)
    if ok.sum() < 4:
        return np.nan
    lx = np.log(x[ok])
    if np.ptp(lx) <= 0:
        return np.nan
    try:
        return float(np.polyfit(lx, np.log(j[ok] / n), 1)[0])
    except (np.linalg.LinAlgError, ValueError):
        return np.nan


# ---------------------------------------------------------------- train
def train(steps=6000, B=256):
    model = FloorNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time()
    for step in range(steps + 1):
        k = int(rng.choice([5, 7, 10, 14, 20, 30, 50]))
        y, L = synth_batch(B, k)
        z, m, s = normalize(y)
        t = torch.tensor(to_t(m, s, L), dtype=torch.float32)
        loss = pinball(model(torch.tensor(z, dtype=torch.float32)), t)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 500 == 0:
            print(f"step {step} loss {loss.item():.4f} {time.time()-t0:.0f}s", flush=True)
    torch.save(model.state_dict(), os.path.join(HERE, MODEL))
    # synthetic validation (hyperparameters are judged only here)
    model.eval()
    for k in KS:
        y, L = synth_batch(4000, k)
        fl = nn_floor(model, y)
        m = y.min(1)
        cov = np.mean((L >= fl[:, 2]) & (L <= fl[:, 0]))
        keep = m > L
        r = (m - fl[:, 1])[keep] / (m - L)[keep]
        sp = baselines(y)["spacing"]
        rs = (m - sp)[keep] / (m - L)[keep]
        print(f"synthetic k={k}: nn median|log r| {np.median(np.abs(np.log(np.clip(r,1e-3,1e3)))):.3f} "
              f"spacing {np.median(np.abs(np.log(np.clip(rs,1e-3,1e3)))):.3f} coverage80 {cov:.3f} "
              f"nn_under {np.mean(r < 1):.2f}")


# ---------------------------------------------------------------- eval on real tasks
def score(m, L, Lh, keep):
    if keep.sum() == 0:
        return np.nan, np.nan
    r = (m - Lh)[keep] / (m - L)[keep]
    return float(np.median(np.abs(np.log(np.clip(r, 1e-3, 1e3))))), float(np.mean(r < 1))


def run_eval(tasks, load, ks, reps, mps_reps, out_name, replace=True):
    """Checkpointed: every finished task is appended to <out_name>_checkpoint.csv at once, and a restart
    skips tasks already there. Each task uses its own seed (crc32 of its id), so a resumed run gives the
    same numbers as an uninterrupted one."""
    import pandas as pd, zlib, csv
    model = FloorNet(); model.load_state_dict(torch.load(os.path.join(HERE, MODEL))); model.eval()
    out = os.path.join(HERE, f"results_{GEN}")
    os.makedirs(out, exist_ok=True)
    ckpt = os.path.join(out, out_name + "_checkpoint.csv")
    progress = os.path.join(out, out_name + "_progress.txt")
    rows = pd.read_csv(ckpt).to_dict("records") if os.path.exists(ckpt) else []
    done = {r["task_id"] for r in rows}
    t0 = time.time(); skipped = 0; new_tasks = 0
    for _, task in tasks.iterrows():
        if task.task_id in done:
            continue
        try:
            v = load(task.task_id)
        except OSError:
            skipped += 1
            continue
        trng = np.random.default_rng(zlib.crc32(task.task_id.encode()))
        L = v.min() if replace else 0.0
        beta = tail_exponent(v) if replace else np.nan
        recs = []
        for k in ks:
            if replace:
                y = trng.choice(v, (reps, k))
            else:  # run logs: draw k distinct runs
                y = np.array([trng.choice(v, k, replace=False) for _ in range(reps)])
            m = y.min(1)
            keep = m > L + (1e-8 if not replace else 0)
            est = baselines(y)
            fl = nn_floor(model, y)
            est["nn"] = fl[:, 1]
            rec = dict(task_id=task.task_id, k=k, hit_rate=float(1 - keep.mean()), beta_hat=beta)
            for c in ("family", "cluster", "alg", "func", "dim"):
                if c in task:
                    rec[c] = task[c]
            for name, Lh in est.items():
                rec[name], under = score(m, L, Lh, keep)
                if name == "nn":
                    rec["nn_under"] = under
            sub = slice(0, mps_reps)
            rec["weibull_mps"], _ = score(m[sub], L, weibull_mps(y[sub]), keep[sub])
            rec["nn_cov80"] = float(np.mean((L >= fl[:, 2]) & (L <= fl[:, 0])))
            recs.append(rec)
        new_file = not os.path.exists(ckpt)
        with open(ckpt, "a", newline="", encoding="utf-8") as fh:  # saved after every task
            w = csv.DictWriter(fh, fieldnames=list(recs[0].keys()))
            if new_file:
                w.writeheader()
            w.writerows(recs)
        rows.extend(recs); done.add(task.task_id); new_tasks += 1
        if new_tasks % 50 == 0:
            part = pd.DataFrame(rows)
            med = part.groupby("k")[["spacing", "weibull_mps", "nn", "nn_cov80", "nn_under"]].median().round(3)
            msg = (f"{len(done)}/{len(tasks)} tasks done (this session {new_tasks}, skipped {skipped}, "
                   f"{time.time()-t0:.0f}s)\n{med.to_string()}\n")
            open(progress, "w", encoding="utf-8").write(msg)
            print(msg, flush=True)
    out = os.path.join(HERE, f"results_{GEN}")
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, out_name + "_per_task.csv"), index=False)
    methods = ["naive", "spacing", "cooke", "weibull_mps", "nn"]
    summ = df.groupby("k")[methods + ["nn_cov80", "nn_under", "hit_rate"]].median()
    summ.to_csv(os.path.join(out, out_name + "_summary_by_k.csv"))
    print(out_name); print(summ.round(3).to_string(), flush=True)
    return df


def eval_real(reps=100, mps_reps=20):
    import pandas as pd
    idx = pd.read_csv(os.path.join(DATA, "index.csv"))
    load = lambda t: np.load(os.path.join(DATA, "tasks", t + ".npy"), allow_pickle=False)
    df = run_eval(idx, load, KS, reps, mps_reps, "tables")
    # P4: split by estimated tail exponent of the full table
    d10 = df[df.k == 10].copy()
    d10["beta_group"] = np.where(d10.beta_hat < 2, "beta<2", "beta>=2")
    print(d10.groupby("beta_group")[["spacing", "cooke", "weibull_mps", "nn"]].median().round(3).to_string())
    print(d10.groupby("beta_group").size().to_string())


def eval_coco(reps=100, mps_reps=20):
    import pandas as pd
    idx = pd.read_csv(os.path.join(DATA, "index_coco.csv"))
    idx = idx[idx.hit_frac < 1]
    load = lambda t: np.load(os.path.join(DATA, "coco_tasks", t + ".npy"), allow_pickle=False)
    run_eval(idx, load, [5, 10], reps, mps_reps, "coco", replace=False)


def eval_coco_new(reps=100, mps_reps=0, n_tasks=2000):
    """Unseen COCO 2010-2023, fixed random subset of tasks (seed 2026)."""
    import pandas as pd
    idx = pd.read_csv(os.path.join(DATA, "index_coco_new.csv"))
    idx = idx[idx.hit_frac < 1].sample(n=n_tasks, random_state=2026)
    load = lambda t: np.load(os.path.join(DATA, "coco_new_tasks", t + ".npy"), allow_pickle=False)
    run_eval(idx, load, [5, 10], reps, mps_reps, "coco_new", replace=False)


if __name__ == "__main__":
    {"train": train, "eval": eval_real, "coco": eval_coco, "coco_new": eval_coco_new}[sys.argv[1]]()
