"""Figures for the revised manuscript (matplotlib, print sizes)."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, protocol as Pr
import run_experiment as E
from gkfp import gkfp, init_partition

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "legend.fontsize": 6,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "font.family": "serif", "pdf.fonttype": 42, "axes.linewidth": 0.6})


def ellipse(ax, mu, S, color, ls="-", lw=1.0, nsig=1.0):
    ev, evec = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1]))
    w, h = 2 * nsig * np.sqrt(ev[1]), 2 * nsig * np.sqrt(ev[0])
    ax.add_patch(Ellipse(mu, w, h, angle=ang, fill=False, ec=color, ls=ls, lw=lw))


def fig_gkfp(path, name="Lithuanian", G_mult=2, lams=(0.0, 0.25, 1.0)):
    di = E.NAMES.index(name)
    X, y, _, _ = data.load(name)
    C = int(y.max()) + 1
    tr, va, te = Pr.stratified_split(y, 1000 * di)
    Xtr, _, _, _ = E.prep(X, y, tr, va, 2)
    ytr = y[tr]
    G = G_mult * C
    U0 = init_partition(len(tr), G, 12345)
    fig, axes = plt.subplots(1, len(lams), figsize=(7.0, 2.35), sharex=True, sharey=True)
    for ax, lam in zip(axes, lams):
        z = E.zeta_of(lam, len(tr), G)
        cl = gkfp(Xtr, G, zeta=z, U0=U0)
        for c in range(C):
            ax.scatter(*Xtr[ytr == c].T, s=2.5, color=SERIES[c], alpha=0.35, lw=0, rasterized=True)
        for j in range(G):
            S = cl["F"][j, :2, :2]
            ellipse(ax, cl["V"][j], S, INK, lw=0.9)
            ax.plot(*cl["V"][j], marker="x", color=INK, ms=4, mew=1.0)
        ax.plot(0, 0, marker="*", color="#ec4647", ms=7, mec="white", mew=0.4, zorder=5)
        ev = np.linalg.eigvalsh(cl["F"][:, :2, :2])
        title = "GK ($\\zeta=0$)" if lam == 0 else f"GKFP ($\\lambda={lam:g}$, $\\zeta={z:.0f}$)"
        ax.set_title(title, color=INK)
        ax.text(0.02, 0.02, f"median condition number {np.median(ev[:, 1] / ev[:, 0]):.1f}",
                transform=ax.transAxes, fontsize=5.8, color=INK2, va="bottom")
        ax.set_xlabel("$x_1$ (standardized)")
        ax.grid(color=GRID, lw=0.4); ax.set_axisbelow(True)
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("$x_2$ (standardized)")
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    fig_gkfp(os.path.join(out, "fig_gkfp.pdf"))


def fig_tradeoff(path, R, key):
    import analyze as A
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.25))
    meths = ["PFC", "SFC", "Chi", "KNN", "SVM", "DT"]
    labels = {"PFC": "PFC (GKFP)", "SFC": "SFC", "Chi": "Chi-FRBCS", "KNN": "KNN", "SVM": "SVM", "DT": "DT"}
    marks = ["o", "s", "^", "D", "v", "P"]
    xs = ["2", "3", "5", "all"]
    for i, mth in enumerate(meths):
        ys = [key["trade_d"][mth][x] for x in xs]
        a1.plot(range(4), ys, marker=marks[i], color=SERIES[i], lw=1.4, ms=4, label=labels[mth],
                mec="white", mew=0.4)
    a1.set_xticks(range(4)); a1.set_xticklabels(["2", "3", "5", "all"])
    a1.set_xlabel("number of selected attributes $d$")
    a1.set_ylabel("mean test accuracy (30 data sets)")
    a1.grid(color=GRID, lw=0.4); a1.set_axisbelow(True)
    a1.legend(ncol=2, frameon=False, loc="upper left")
    a1.set_title("(a) accuracy vs. number of attributes", loc="left")
    # (b) accuracy vs number of conditions
    pts = [("PFC@G=1C", "PFC, $G=C$", 0, "o"), ("PFC@G=2C", "PFC, $G=2C$", 0, "o"), ("PFC@G=3C", "PFC, $G=3C$", 0, "o"),
           ("SFC", "SFC", 1, "s"), ("Chi", "Chi-FRBCS", 2, "^"), ("DT", "DT", 5, "P"),
           ("DT-d2", "DT, depth $\\leq$ 2", 5, "P"), ("DT-d3", "DT, depth $\\leq$ 3", 5, "P"), ("GK-conv", "GK + conv.", 6, "X")]
    for v, lab, ci, mk in pts:
        acc = A.mean_table(R, [v], "acc")[0].iloc[:, 0].mean()
        nc = key["complexity"][v]["cond"]
        a2.plot(nc, acc, marker=mk, color=SERIES[ci], ms=5, ls="none", mec="white", mew=0.4)
        off = {"PFC@G=1C": (5, -2), "PFC@G=2C": (4, -9), "PFC@G=3C": (5, -3), "GK-conv": (-42, 2), "SFC": (5, 0),
               "DT-d3": (-62, 3), "DT-d2": (5, -2), "DT": (-14, -10), "Chi": (-44, -10)}.get(v, (4, 2))
        a2.annotate(lab, (nc, acc), xytext=off, textcoords="offset points", fontsize=5.6, color=INK)
    a2.set_xscale("log")
    a2.set_xlabel("mean number of conditions (log scale)")
    a2.set_ylabel("mean test accuracy")
    a2.grid(color=GRID, lw=0.4, which="both"); a2.set_axisbelow(True)
    a2.set_title("(b) accuracy vs. rule-base size", loc="left")
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_tradeoff_cv(path, R, key):
    import analyze as A
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(7.0, 2.55))
    gs = GridSpec(1, 2, width_ratios=[1.55, 1.0], figure=fig)
    a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    meths = ["PFC", "SFC", "Chi", "KNN", "SVM", "DT"]
    labels = {"PFC": "PFC (GKFP)", "SFC": "SFC", "Chi": "Chi-FRBCS", "KNN": "KNN", "SVM": "SVM", "DT": "DT"}
    ds = [2, 3, 4, 5, "all"]
    w = 0.13
    for i, mth in enumerate(meths):
        vals, pos = [], []
        for j, dd in enumerate(ds):
            mm, _ = A.mean_table(R, [f"{mth}@d={dd}"], "acc")
            vals.append(mm.iloc[:, 0].dropna().values)
            pos.append(j + (i - 2.5) * w)
        bp = a1.boxplot(vals, positions=pos, widths=w * 0.85, patch_artist=True, showfliers=True,
                        medianprops=dict(color="white", lw=0.9), whiskerprops=dict(color=SERIES[i], lw=0.7),
                        capprops=dict(color=SERIES[i], lw=0.7),
                        flierprops=dict(marker="o", ms=1.6, mfc=SERIES[i], mec="none", alpha=0.8))
        for b in bp["boxes"]:
            b.set(facecolor=SERIES[i], edgecolor=SERIES[i], lw=0.6)
        a1.plot(pos, [v.mean() for v in vals], ls="none", marker="D", ms=2.2, mfc="white", mec=INK, mew=0.4, zorder=5)
        a1.plot([], [], color=SERIES[i], lw=5, label=labels[mth])
    a1.plot([], [], ls="none", marker="D", ms=2.5, mfc="white", mec=INK, mew=0.4, label="mean")
    a1.set_xticks(range(len(ds))); a1.set_xticklabels(["2", "3", "4", "5", "all"])
    a1.set_xlim(-0.55, len(ds) - 0.45)
    a1.set_xlabel("number of selected attributes $d$")
    a1.set_ylabel("test accuracy (mean over runs)")
    a1.grid(axis="y", color=GRID, lw=0.4); a1.set_axisbelow(True)
    a1.legend(ncol=4, frameon=False, loc="lower left", fontsize=5.5, handlelength=1.2, columnspacing=0.8)
    a1.set_ylim(0.12, 1.01)
    a1.set_title("(a) accuracy over the 30 data sets vs. number of attributes", loc="left")
    pts = [("PFC@G=1C", "PFC, $G=C$", 0, "o"), ("PFC@G=2C", "PFC, $G=2C$", 0, "o"), ("PFC@G=3C", "PFC, $G=3C$", 0, "o"),
           ("PFC@G=4C", "PFC, $G=4C$", 0, "o"), ("SFC", "SFC", 1, "s"), ("Chi", "Chi-FRBCS", 2, "^"), ("DT", "DT", 5, "P"),
           ("DT-d2", "DT, depth $\\leq$ 2", 5, "P"), ("DT-d3", "DT, depth $\\leq$ 3", 5, "P"), ("GK-conv", "GK + conv.", 6, "X")]
    for v, lab, ci, mk in pts:
        c = key["complexity"][v]
        a2.plot(c["cond"], c["acc"], marker=mk, color=SERIES[ci], ms=5, ls="none", mec="white", mew=0.4)
        a2.annotate(lab, (c["cond"], c["acc"]), xytext=OFFS.get(v, (4, 2)), textcoords="offset points", fontsize=5.6, color=INK)
    a2.set_xscale("log")
    a2.set_xlabel("mean number of conditions (log scale)")
    a2.set_ylabel("mean test accuracy")
    a2.grid(color=GRID, lw=0.4, which="both"); a2.set_axisbelow(True)
    a2.set_title("(b) accuracy vs. rule-base size", loc="left")
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(path, dpi=300)
    plt.close(fig)


OFFS = {}
