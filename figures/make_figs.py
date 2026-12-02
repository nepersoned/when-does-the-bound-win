"""Figures for the CPAIOR draft. Reads results_sweep/*.csv, results_w5/dense.csv, results_w5/jspbig*.csv and
results_checks/per_task.csv.
  ../python -I make_figs.py
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
STAT = ["E4_maxlb_spacing", "E5_ratio", "E6_qr", "E7_gbm", "E9_v2"]
BLUE, ORANGE, GREEN, GRAY, INK = "#0072B2", "#D55E00", "#009E73", "#6b6b6b", "#111111"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6})

d = pd.concat([pd.read_csv(os.path.join(ROOT, "results_sweep", f)) for f in os.listdir(os.path.join(ROOT, "results_sweep")) if f.endswith(".csv")])
d["bed"] = np.where(d.dataset == "factory", d.group, d.dataset)
dense = pd.read_csv(os.path.join(ROOT, "results_w5", "dense.csv"))
NAMES = {"tables": "Exhaustive tables", "coco": "COCO", "rcpsp": "RCPSP j30 (integer obj.)", "jsp": "JSP", "weise": "Weise JSSP", "tsp": "TSP (2-opt)", "gap": "GAP (MIP)"}
REAL = {"jsp": (0.495, 0.13), "rcpsp": (3.5, 3.0), "weise": (1.69, 0.73), "tsp": (2.44, 0.22), "gap": (0.21, 0.0)}   # task -> group -> overall medians
C588 = "c0.588" if "c0.588" in dense.columns else "c0.6"

# ---------------- Figure 1: the map at k = 10
fig, AX = plt.subplots(2, 4, figsize=(7.0, 3.3), sharey=True); axes = AX.ravel()
for ax, bed in zip(axes, ["coco", "tables", "jsp", "weise", "rcpsp", "tsp", "gap"]):
    if bed in ("tsp", "gap"):
        t = d[(d.bed == bed) & (d.k == 10) & (d.gamma > 0)].groupby(["gamma", "group"])[["E1_min", "E8_v1b", "E5_ratio"]].median().groupby("gamma").median()
        t.columns = ["E1", "E8", C588]
    else:
        t = dense[dense.bed == bed].groupby(["gamma", "group"])[["E1", "E8", C588]].median().groupby("gamma").median()
    t = t[t.index > 0]; x = np.array(t.index)
    env = d[(d.bed == bed) & (d.k == 10) & (d.gamma > 0)].groupby(["gamma", "group"])[STAT].median().groupby("gamma").median().min(axis=1)
    env = env[env.index <= 1.0]
    gmin = float(t.E1.iloc[0]); sw = 0.42 * gmin
    ax.axvspan(0.008, sw, color="#e8f1f8", lw=0); ax.axvspan(gmin, 1.0, color="#f6ece4", lw=0)
    ax.plot(x, x, color=INK, lw=1.2, ls="--", label="bound only")
    ax.plot(x, t.E1.values, color=GRAY, lw=1.0, ls="-.", label=r"minimum ($\gamma^*_{\min}$)")
    ax.plot(x, t[C588].values, color=BLUE, lw=1.5, label="E5 (fixed blend)")
    ax.plot(x, t.E8.values, color=GREEN, lw=1.2, label="E8 (clipped)")
    ax.plot(env.index, env.values, color=BLUE, lw=0.8, ls=":", label="envelope (best per $\\gamma$)")
    if bed in REAL:
        for gv, lab, mk in zip(REAL[bed], ("weak", "strong"), ("o", "s")):
            if gv <= 0:
                ax.annotate(f"{lab}: exact (median)", xy=(0.04, 0.06), xycoords="axes fraction", fontsize=6, color=ORANGE)
            elif gv <= 1.0:
                ax.plot([gv], [gv], marker=mk, ms=4.5, mfc="white", mec=ORANGE, mew=1.2, ls="none", label=f"real {lab} bound")
            else:
                ax.annotate(f"{lab} {gv:g}" + r"$\rightarrow$", xy=(0.97, 0.06 if lab == "weak" else 0.16), xycoords="axes fraction",
                            ha="right", fontsize=6, color=ORANGE)
    if bed == "rcpsp":
        ax.axvspan(0.008, 0.333, facecolor="none", edgecolor="#bbbbbb", hatch="////", lw=0)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.008, 1.0); ax.set_ylim(0.004, 1.2)
    ax.set_title(NAMES[bed], fontsize=7.5)
AX[0, 0].set_ylabel(r"median error $|\hat L-L|/H$"); AX[1, 0].set_ylabel(r"median error $|\hat L-L|/H$")
fig.supxlabel(r"distance of the bound below the optimum, $\gamma = (L-LB)/H$", fontsize=8, y=0.035)
h, l = axes[2].get_legend_handles_labels()
axes[7].axis("off"); axes[7].legend(h, l, loc="center", frameon=False, fontsize=6.5)
fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=0.3)
fig.savefig(os.path.join(HERE, "fig_map.pdf"), bbox_inches="tight"); plt.close(fig)

# ---------------- Figure 2: (a) the minimum on 200-run job-shop pools; (b) drift of bound-aware estimates (tables)
fig, axes = plt.subplots(1, 2, figsize=(5.2, 1.75))
cv = pd.read_csv(os.path.join(ROOT, "results_w5", "jspbig_curve.csv")).set_index("k")
ax = axes[0]
ax.plot(cv.index, cv.obs, color=INK, marker="o", ms=3, lw=1.2, label="observed")
ax.plot(cv.index, cv["pred_powerlaw_k<=10"], color=BLUE, lw=1.2, ls="--", label=r"power law, fit $k\leq10$")
ax.plot(cv.index, cv["pred_endpoint_k<=10"], color=ORANGE, lw=1.2, ls=":", label=r"endpoint $L+0.076H$, fit $k\leq10$")
ax.axvspan(10.5, 55, color="#f2f2f2", lw=0)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([2, 5, 10, 20, 50]); ax.set_xticklabels(["2", "5", "10", "20", "50"])
ax.set_yticks([0.2, 0.3, 0.5, 0.8]); ax.set_yticklabels(["0.2", "0.3", "0.5", "0.8"]); ax.minorticks_off()
ax.set_xlabel("runs $k$"); ax.set_ylabel(r"median $(m-L)/H$"); ax.set_title("(a) JSP, 200-run pools (20 instances)", fontsize=7.5)
ax.legend(frameon=False, fontsize=6.5, loc="lower left")
c = pd.read_csv(os.path.join(ROOT, "results_checks", "per_task.csv"))
ax = axes[1]
g = c[c.dataset == "tables"].groupby("k")[["min_gap", "s_E8", "s_E9g03"]].median()
ax.plot(g.index, g.min_gap, color=INK, marker="o", ms=3, lw=1.2, label="minimum")
ax.plot(g.index, g.s_E8, color=GREEN, marker="s", ms=3, lw=1.0, label="bound-free E8")
ax.plot(g.index, g.s_E9g03, color=BLUE, marker="^", ms=3, lw=1.4, label=r"bound-aware E9 ($\gamma=0.3$)")
ax.axhline(0, color="#bbbbbb", lw=0.6)
ax.set_xticks([5, 10, 20]); ax.set_xlabel("runs $k$"); ax.set_ylabel(r"signed error $(\hat L-L)/H$")
ax.set_title("(b) Exhaustive tables", fontsize=7.5); ax.set_ylim(-0.02, 0.75); ax.legend(frameon=False, fontsize=6.5, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_stall.pdf"), bbox_inches="tight"); plt.close(fig)
print("ok")
