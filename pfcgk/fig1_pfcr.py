"""Fig. 1 for the refined PFC: from class-wise clusters to rules (Lithuanian, first split, training set).

(a)-(c) class-wise GK / GKFP clusters (G_c = 2 per class, same initial partitions), one-standard-deviation ellipses
of the data block of F_j, and the Gaussian membership functions obtained by projecting each cluster on the two
attributes (top and right strips); (d) the tested PFC-R of the first run after fine-tuning and simplification.

python fig1_pfcr.py OUT_PDF CFG_JSON
"""
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Ellipse
import data
import protocol as Pr
import run_experiment as E
import gkfp
from gkfp import gkfp_ms
import interpret_pfcr as IP

SERIES = ["#257de0", "#f47230"]
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "pdf.fonttype": 42, "axes.linewidth": 0.6, "axes.titlelocation": "left"})


def ellipse(ax, mu, sd, color, lw=0.9, ls="-"):
    ax.add_patch(Ellipse(mu, 2 * sd[0], 2 * sd[1], fill=False, ec=color, lw=lw, ls=ls))


def panel(fig, spec, Xtr, ytr, rules, title, letter, lim, show_y):
    """rules: list of (centre (2,), sd (2,), class colour, active (2,) bools)."""
    sub = GridSpecFromSubplotSpec(2, 2, subplot_spec=spec, width_ratios=[4, 1], height_ratios=[1, 4],
                                  wspace=0.06, hspace=0.06)
    ax = fig.add_subplot(sub[1, 0])
    top = fig.add_subplot(sub[0, 0], sharex=ax)
    right = fig.add_subplot(sub[1, 1], sharey=ax)
    for c in range(2):
        ax.scatter(*Xtr[ytr == c].T, s=2.0, color=SERIES[c], alpha=0.3, lw=0, rasterized=True)
    g = np.linspace(lim[0], lim[1], 300)
    for mu, sd, col, act in rules:
        sdx = [sd[0] if act[0] else 40, sd[1] if act[1] else 40]
        ellipse(ax, mu, sdx, col)
        ax.plot(*mu, marker="x", color=col, ms=3.5, mew=0.9)
        if act[0]:
            top.plot(g, np.exp(-0.5 * ((g - mu[0]) / sd[0]) ** 2), color=col, lw=0.9)
        if act[1]:
            right.plot(np.exp(-0.5 * ((g - mu[1]) / sd[1]) ** 2), g, color=col, lw=0.9)
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color=GRID, lw=0.4); ax.set_axisbelow(True)
    ax.set_xlabel("$x_1$")
    if show_y:
        ax.set_ylabel("$x_2$")
    else:
        ax.tick_params(labelleft=False)
    top.set_ylim(0, 1.15); right.set_xlim(0, 1.15)
    top.set_yticks([]); right.set_xticks([])
    top.tick_params(labelbottom=False, length=0); right.tick_params(labelleft=False, length=0)
    for a in (top, right):
        for s in a.spines.values():
            s.set_visible(False)
    top.set_title(title, color=INK, pad=2)
    top.text(-0.02, 1.25, letter, transform=top.transAxes, fontweight="bold", fontsize=8, va="bottom", ha="right")
    return ax


def main(out, cfg):
    name = "Lithuanian"
    di = E.NAMES.index(name)
    X, y, _, _ = data.load(name)
    tr, va, te = Pr.stratified_split(y, 1000 * di)
    Xtr, _, _, _ = E.prep(X, y, tr, va, 2)
    ytr = y[tr]
    lim = (-3.3, 3.3)
    gkfp.N_START = 5
    fig = plt.figure(figsize=(7.2, 2.15))
    gs = GridSpec(1, 4, figure=fig, wspace=0.16)
    info = {}
    for i, lam in enumerate((0.0, 0.1, 1.0)):
        rules = []
        for c in range(2):
            Xc = Xtr[ytr == c]
            g = 2
            cl = gkfp_ms(Xc, g, zeta=lam * len(Xc) / g, seed=4242 + 7919 * c)
            for j in range(g):
                sd = np.sqrt(np.diag(cl["F"][j][:2, :2]))
                rules.append((cl["V"][j, :2], sd, SERIES[c], (True, True)))
        info[lam] = [(r[0].round(2).tolist(), r[1].round(2).tolist()) for r in rules]
        title = "GK, class-wise" if lam == 0 else f"GKFP, $\\lambda={lam:g}$"
        panel(fig, gs[i], Xtr, ytr, rules, title, "abc"[i], lim, i == 0)
    rp = IP.reproduce(name, 0, tuple(cfg))
    m = rp["model"]
    th = np.exp(m.Q - m.Q.max(1, keepdims=True)); th /= th.sum(1, keepdims=True)
    rules = [(m.c[j], np.exp(m.s[j]), SERIES[int(np.argmax(th[j]))], tuple(m.M[j] > 0)) for j in range(m.n_rules)]
    panel(fig, gs[3], Xtr, ytr, rules, "PFC-R (tested model)", "d", lim, False)
    fig.savefig(out, dpi=400, bbox_inches="tight", pad_inches=0.02)
    info["pfcr"] = dict(cfg=[str(c) for c in cfg], rules=m.n_rules, cond=int(m.M.sum()),
                        theta=th.round(3).tolist(), test_acc=float(np.mean(m.predict(rp["Xte"]) == rp["y"][rp["te"]])))
    return fig, info


if __name__ == "__main__":
    main(sys.argv[1], json.loads(sys.argv[2]))
