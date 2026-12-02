"""V2 = v1b DeepSets + a cheap lower bound input. The bound is an input feature b = log(1 + (m - LB)/s)
with a 'has bound' flag; predictions are clipped so that LB <= floor <= m. Half of synthetic tasks carry a bound
LB = L - gap, gap spread from much smaller to much larger than the headroom.
  python -I floor_v2.py train | eval
"""
import os, sys, math, time, csv, zlib, importlib.util
os.environ.setdefault("FLOOR_GEN", "v1b")
HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("floor_v1", os.path.join(HERE, "floor_v1.py"))
V1 = importlib.util.module_from_spec(_s); _s.loader.exec_module(V1)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

torch.set_num_threads(2); torch.manual_seed(2)
rng = np.random.default_rng(2)
DATA = V1.DATA
OUT = os.path.join(HERE, "results_v2")


class FloorNetLB(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(3, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(h + 3, h), nn.ReLU(), nn.Linear(h, 3))

    def forward(self, z, b, has):
        B, k = z.shape
        rank = torch.arange(k, dtype=z.dtype).expand(B, k) / k
        logk = torch.full((B, k), math.log(k), dtype=z.dtype)
        pooled = self.phi(torch.stack([torch.log1p(z), rank, logk], -1)).mean(1)
        out = self.rho(torch.cat([pooled, logk[:, :1], b[:, None], has[:, None]], -1))
        return torch.cat([out[:, :1], Fn.softplus(out[:, 1:])], -1).cumsum(-1)


def prep(y, LB):
    """LB: array with nan where no bound."""
    z, m, s = V1.normalize(y)
    has = np.isfinite(LB).astype(np.float32)
    bval = np.where(has > 0, np.log1p(np.maximum(m - np.nan_to_num(LB), 0) / s), 0.0).astype(np.float32)
    return z, m, s, bval, has


def predict(model, y, LB):
    z, m, s, b, has = prep(y, LB)
    with torch.no_grad():
        q = model(torch.tensor(z, dtype=torch.float32), torch.from_numpy(b), torch.from_numpy(has)).numpy()
    delta = np.maximum(np.exp(q) - V1.EPS, 0)
    fl = m[:, None] - s[:, None] * delta
    lb = np.where(has > 0, np.nan_to_num(LB, nan=-np.inf), -np.inf)
    return np.maximum(fl, lb[:, None])  # never below a valid bound


def synth(B, k):
    y, L = V1.synth_batch(B, k)
    m = y.min(1); head = np.maximum(np.median(y, 1) - L, 1e-9)
    gap = head * np.exp(rng.uniform(math.log(0.003), math.log(5), B))
    LB = np.where(rng.random(B) < 0.5, L - gap, np.nan)
    return y, L, LB


def train(steps=6000, Bsz=256):
    model = FloorNetLB(); print("params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    val = {k: synth(2000, k) for k in (10, 20)}  # fixed validation set -> smooth learning curve
    t0 = time.time()
    for step in range(steps + 1):
        k = int(rng.choice([5, 7, 10, 14, 20, 30, 50]))
        y, L, LB = synth(Bsz, k)
        z, m, s, b, has = prep(y, LB)
        t = torch.tensor(V1.to_t(m, s, L), dtype=torch.float32)
        loss = V1.pinball(model(torch.tensor(z, dtype=torch.float32), torch.from_numpy(b), torch.from_numpy(has)), t)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if step % 500 == 0:
            with torch.no_grad():
                vl = []
                for k, (yv, Lv, LBv) in val.items():
                    zv, mv, sv, bv, hv = prep(yv, LBv)
                    vl.append(V1.pinball(model(torch.tensor(zv, dtype=torch.float32), torch.from_numpy(bv),
                                               torch.from_numpy(hv)), torch.tensor(V1.to_t(mv, sv, Lv), dtype=torch.float32)).item())
            print(f"step {step} train {loss.item():.4f} val {np.mean(vl):.4f} {time.time()-t0:.0f}s", flush=True)
            torch.save(model.state_dict(), os.path.join(HERE, "model_v2.pt"))
    torch.save(model.state_dict(), os.path.join(HERE, "model_v2.pt"))


def eval_factory(reps=200):
    import pandas as pd
    v1 = V1.FloorNet(); v1.load_state_dict(torch.load(os.path.join(HERE, "model_v1b.pt"))); v1.eval()
    model = FloorNetLB(); model.load_state_dict(torch.load(os.path.join(HERE, "model_v2.pt"))); model.eval()
    idx = pd.read_csv(os.path.join(DATA, "index_factory.csv"))
    os.makedirs(OUT, exist_ok=True); rows = []
    for _, t in idx.iterrows():
        v = np.load(os.path.join(DATA, "factory_tasks", t.task_id + ".npy"), allow_pickle=False)
        L, LBv = float(t.opt), float(t.lb)
        trng = np.random.default_rng(zlib.crc32(t.task_id.encode()))
        for k in (5, 10, 20):
            y = np.array([trng.choice(v, k, replace=False) for _ in range(reps)])
            m = y.min(1); keep = m > L
            ys = np.sort(y, 1)
            est = {"naive": m, "spacing": 2 * ys[:, 0] - ys[:, 1], "lb_only": np.full(reps, LBv)}
            est["max_lb_spacing"] = np.maximum(est["spacing"], LBv)
            est["v1b"] = V1.nn_floor(v1, y)[:, 1]
            fl2 = predict(model, y, np.full(reps, LBv)); est["v2"] = fl2[:, 1]
            fl2n = predict(model, y, np.full(reps, np.nan)); est["v2_nobound"] = fl2n[:, 1]
            rec = dict(task_id=t.task_id, family=t.family, k=k, hit_rate=float(1 - keep.mean()), lb_gap_rel=t.lb_gap_rel)
            for name, Lh in est.items():
                rec[name], under = V1.score(m, L, Lh, keep)
                rec[name + "_under"] = under
            rec["v2_cov80"] = float(np.mean((L >= fl2[:, 2]) & (L <= fl2[:, 0])))
            rows.append(rec)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "factory_per_task.csv"), index=False)
    cols = ["naive", "spacing", "lb_only", "max_lb_spacing", "v1b", "v2_nobound", "v2", "v2_cov80", "hit_rate"]
    print(df.groupby(["family", "k"])[cols].median().round(3).to_string())
    print(df.groupby(["family", "k"])[["lb_only_under", "max_lb_spacing_under", "v2_under"]].median().round(2).to_string())


if __name__ == "__main__":
    {"train": train, "eval": eval_factory}[sys.argv[1]]()
