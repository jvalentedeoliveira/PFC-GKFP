"""Fig. 2 of the paper, with FIGS among the compared methods; prints the numbers quoted in the accuracy--size section.

(a) For a fixed number d of selected attributes (Fisher or mRMR, chosen on the validation set), the distribution over
the 30 data sets of each method's mean test accuracy; 'all' = all attributes. (b) Mean test accuracy against the mean
number of conditions (rule-based models and trees; FIGS: conditions summed over its trees).

python make_fig2_figs.py PFCR_RESULTS_DIR OUT_PDF [FIGS_DIR]
"""
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
import analyze as A
import merge_figs as MG
import fig2_tradeoff_pfcr as F            # sets the rcParams of the original figure

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})
METHS = ["PFCR", "SFC", "Chi", "FIGS", "DT", "KNN", "SVM"]
LABELS = dict(F.LABELS, FIGS="FIGS")
COLS = dict(F.COLS, FIGS="#e0603a")
DS = F.DS


def fixed_d(R, m, dd):
    out = {}
    for name, res in R.items():
        if dd == "all":
            if m == "PFCR":
                v = "PFCR@d=all" if res["D"] > 5 else "PFCR@d=5"
            elif m == "FIGS":
                v = f"{m}@d=all"
            else:
                v = f"old:{m}@d=all"
        else:
            v = f"{m}@d={dd}"
        a = [run["sel"][v]["test"]["acc"] for run in res["runs"] if v in run["sel"]]
        if a:
            out[name] = np.mean(a)
    return np.array(list(out.values()))


PTS = [("PFCR@Gc=1", "$G_c=1,2,3$", "PFCR", "o"), ("PFCR@Gc=2", "", "PFCR", "o"), ("PFCR@Gc=3", "", "PFCR", "o"),
       ("PFCR", "PFC-R", "PFCR", "*"), ("old:PFC", "two-phase PFC", "old", "o"), ("SFC", "SFC", "SFC", "s"),
       ("Chi", "Chi-FRBCS", "Chi", "^"), ("FIGS", "FIGS", "FIGS", "D"), ("DT", "DT", "DT", "P"),
       ("DT-d2", "DT, depth $\\leq2$", "DT", "P"), ("DT-d3", "DT, depth $\\leq3$", "DT", "P")]
OFFS = {"PFCR": (2, 8, "center", "bottom"), "PFCR@Gc=1": (0, -7, "center", "top"), "Chi": (0, 7, "center", "bottom"),
        "DT": (0, 6, "center", "bottom"), "FIGS": (0, -7, "center", "top"), "old:PFC": (-5, 0, "right", "center")}


def main(resdir, out, figsdir=None, title_a="SFC and Chi-FRBCS lose accuracy with all attributes",
         title_b="PFC-R: most accurate of these models", ylim_b=(0.74, 0.815), offs=None):
    MG.patch_loader(figsdir)
    R = A.load_all(resdir)
    vals = {(m, dd): fixed_d(R, m, dd) for m in METHS for dd in DS}
    fig = plt.figure(figsize=(7.2, 2.9))
    gs = GridSpec(1, 2, width_ratios=[1.5, 1.0], figure=fig, wspace=0.28)
    a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    w = 0.1
    k = len(METHS)
    for i, m in enumerate(METHS):
        pos = [j + (i - (k - 1) / 2) * w for j in range(len(DS))]
        vv = [vals[(m, dd)] for dd in DS]
        bp = a1.boxplot(vv, positions=pos, widths=w * 0.85, patch_artist=True, showfliers=True,
                        medianprops=dict(color="white", lw=0.9), whiskerprops=dict(color=COLS[m], lw=0.7),
                        capprops=dict(color=COLS[m], lw=0.7), flierprops=dict(marker="o", ms=1.8, mfc=COLS[m], mec="none"))
        for b in bp["boxes"]:
            b.set(facecolor=COLS[m], edgecolor=COLS[m], lw=0.5)
        a1.plot(pos, [v.mean() for v in vv], ls="none", marker="D", ms=2.3, mfc="white", mec="#191919", mew=0.5, zorder=5)
    a1.set_xticks(range(len(DS)))
    a1.set_xticklabels(["2", "3", "4", "5", "all"])
    a1.set_xlim(-0.55, len(DS) - 0.45)
    a1.set_ylim(0.3, 1.04)
    a1.set_xlabel("number of selected attributes $d$")
    a1.set_ylabel("test accuracy (mean of 10 runs)")
    h = [Patch(color=COLS[m], label=LABELS[m]) for m in METHS] + \
        [Line2D([], [], ls="none", marker="D", ms=3, mfc="white", mec="#191919", mew=0.5, label="mean")]
    a1.legend(handles=h, ncol=9, loc="upper left", bbox_to_anchor=(-0.02, -0.2), handlelength=1.1, columnspacing=0.8)
    if title_a:
        a1.set_title(title_a)
    P = {v: F.size_acc(R, v) for v, *_ in PTS}
    cx = [P[f"PFCR@Gc={g}"][0] for g in (1, 2, 3)]
    cy = [P[f"PFCR@Gc={g}"][1] for g in (1, 2, 3)]
    a2.plot(cx, cy, color=COLS["PFCR"], lw=0.8, zorder=1)
    offs = dict(OFFS, **(offs or {}))
    for v, lab, mm, mk in PTS:
        x, y = P[v]
        a2.plot(x, y, marker=mk, color=COLS[mm], ms=7 if mk == "*" else (4.5 if mk == "D" else 5.5), ls="none",
                mec="white", mew=0.5, zorder=3)
        dx, dy, ha, va = offs.get(v, (5, 0, "left", "center"))
        a2.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, color="#191919", ha=ha, va=va)
    a2.set_xscale("log")
    a2.set_xlim(0.7, 700)
    a2.xaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100, 300]))
    a2.xaxis.set_major_formatter(FixedFormatter(["1", "3", "10", "30", "100", "300"]))
    a2.xaxis.set_minor_locator(NullLocator())
    a2.set_ylim(*ylim_b)
    a2.set_xlabel("mean number of conditions (log scale)")
    a2.set_ylabel("mean test accuracy")
    if title_b:
        a2.set_title(title_b)
    a1.text(-0.18, 1.02, "a", transform=a1.transAxes, fontweight="bold", fontsize=9, va="bottom")
    a2.text(-0.25, 1.02, "b", transform=a2.transAxes, fontweight="bold", fontsize=9, va="bottom")
    fig.savefig(out)
    K = {"size_acc": {v: dict(cond=float(c), acc=float(a)) for v, (c, a) in P.items()},
         "by_d": {f"{m}@{dd}": float(np.mean(v)) for (m, dd), v in vals.items()}}
    return fig, K


if __name__ == "__main__":
    _, K = main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    print(json.dumps(K, indent=1))
