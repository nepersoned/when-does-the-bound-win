"""Figure: per-instance best weight (on 15 runs) vs rho/(1+rho) (rho on the other 15 runs), HiGHS runs on
GAP (test 4), CFL (test 6) and MIPLIB (test 5). Output: fig_rho.pdf.
  ../python -I make_fig_rho.py
"""
import os, importlib.util, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
def _load(n, f):
    s = importlib.util.spec_from_file_location(n, os.path.join(ROOT, f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
RP = _load("rp", "rho_proxy.py"); MA = _load("ma", "miplib_analysis.py"); SC = _load("sca", "setcover_analysis.py"); CF = _load("cf", "cfl_analysis.py")
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
CS = RP.CS; rng = np.random.default_rng(7)


def split_points(xs):
    out = []
    for t in xs:
        v = np.asarray(t["v"]); idx = rng.permutation(len(v)); a, b = v[idx[:15]], v[idx[15:]]
        Ha = float(np.median(a) - t["L"])
        if Ha <= 0 or len(b) < 10: continue
        ma = np.array([a[rng.choice(len(a), 10, replace=False)].min() for _ in range(200)]); g_a = float(np.median((ma - t["L"]) / Ha))
        rho_a = ((t["L"] - t["LB"]) / Ha) / g_a if g_a > 0 else np.inf
        mb = np.array([b[rng.choice(len(b), 10, replace=False)].min() for _ in range(200)])
        est = t["LB"] + CS[:, None] * (mb - t["LB"])[None, :]
        err = np.median(np.abs(np.minimum(np.maximum(est, t["LB"]), mb[None, :]) - t["L"]), 1); cb = float(CS[int(np.argmin(err))])
        if 0 < cb < 1 and np.isfinite(rho_a): out.append((rho_a / (1 + rho_a), cb))
    return np.array(out)


if __name__ == "__main__":
    SC.D = "./data/gaphighs"
    sets = {"GAP (HiGHS)": [t for v in SC.build().values() for t in v],
            "CFL (HiGHS)": [t for v in CF.build()[0].values() for t in v],
            "MIPLIB (HiGHS)": [t for v in MA.build()[0].values() for t in v]}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), sharex=True, sharey=True)
    for ax, (nm, xs) in zip(axs, sets.items()):
        P = split_points(xs); s = spearmanr(P[:, 0], P[:, 1])[0]
        ax.scatter(P[:, 0], P[:, 1], s=5, alpha=0.5, color="#2a6fb0", linewidths=0)
        ax.plot([0, 1], [0, 1], color="0.4", lw=0.8, ls="--")
        ax.set_title(f"{nm}: n={len(P)}, Spearman {s:.2f}", fontsize=7.5)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.tick_params(labelsize=7)
        print(nm, len(P), round(s, 3), round(float(np.median(np.abs(P[:, 0] - P[:, 1]))), 3))
    axs[0].set_ylabel("best weight (remaining runs)", fontsize=7.5)
    for ax in axs: ax.set_xlabel(r"$\rho/(1+\rho)$ (15 runs)", fontsize=7.5)
    fig.tight_layout(pad=0.3); fig.savefig(os.path.join(HERE, "fig_rho.pdf"))
