"""Fig. 2 for the refined PFC (run_pfcr.py results).

(a) For a fixed number d of selected attributes (Fisher or mRMR, chosen on the validation set), the distribution
over the 30 data sets of each method's mean test accuracy; 'all' = all attributes (Fisher order; PFC-R with a
coarse grid when D > 5). (b) Mean test accuracy against the mean number of conditions.

python fig2_tradeoff_pfcr.py RESULTS_DIR OUT_PDF
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
import analyze as A

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
                     "axes.titlelocation": "left", "savefig.bbox": "tight", "savefig.dpi": 400, "pdf.fonttype": 42})
METHS = ["PFCR", "SFC", "Chi", "KNN", "SVM", "DT"]
LABELS = {"PFCR": "PFC-R", "SFC": "SFC", "Chi": "Chi-FRBCS", "KNN": "KNN", "SVM": "SVM", "DT": "DT"}
COLS = {"PFCR": "#1b3f8b", "SFC": "#b0835f", "Chi": "#4f7a4f", "KNN": "#8c4a55", "SVM": "#958aa6", "DT": "#76655f",
        "old": "#6f9fd8"}
DS = [2, 3, 4, 5, "all"]


def fixed_d(R, m, dd):
    out = {}
    for name, res in R.items():
        if dd == "all":
            v = ("PFCR@d=all" if res["D"] > 5 else "PFCR@d=5") if m == "PFCR" else f"old:{m}@d=all"
        else:
            v = f"{m}@d={dd}"
        a = [run["sel"][v]["test"]["acc"] for run in res["runs"] if v in run["sel"]]
        if a:
            out[name] = np.mean(a)
    return np.array(list(out.values()))


def size_acc(R, v):
    acc = np.mean([np.mean([run["sel"][v]["test"]["acc"] for run in res["runs"]]) for res in R.values()])
    cond = np.mean([np.mean([run["sel"][v]["test"]["n_cond"] for run in res["runs"]]) for res in R.values()])
    return cond, acc


def main(resdir, out, pts=None, offs=None, title_a=None, title_b=None, ylim_b=None):
    R = A.load_all(resdir)
    vals = {(m, dd): fixed_d(R, m, dd) for m in METHS for dd in DS}
    fig = plt.figure(figsize=(7.2, 2.9))
    gs = GridSpec(1, 2, width_ratios=[1.5, 1.0], figure=fig, wspace=0.28)
    a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    w = 0.13
    for i, m in enumerate(METHS):
        pos = [j + (i - 2.5) * w for j in range(len(DS))]
        vv = [vals[(m, dd)] for dd in DS]
        bp = a1.boxplot(vv, positions=pos, widths=w * 0.85, patch_artist=True, showfliers=True,
                        medianprops=dict(color="white", lw=1.0), whiskerprops=dict(color=COLS[m], lw=0.8),
                        capprops=dict(color=COLS[m], lw=0.8), flierprops=dict(marker="o", ms=2, mfc=COLS[m], mec="none"))
        for b in bp["boxes"]:
            b.set(facecolor=COLS[m], edgecolor=COLS[m], lw=0.6)
        a1.plot(pos, [v.mean() for v in vv], ls="none", marker="D", ms=2.6, mfc="white", mec="#191919", mew=0.5, zorder=5)
    a1.set_xticks(range(len(DS)))
    a1.set_xticklabels(["2", "3", "4", "5", "all"])
    a1.set_xlim(-0.55, len(DS) - 0.45)
    a1.set_ylim(0.3, 1.04)
    a1.set_xlabel("number of selected attributes $d$")
    a1.set_ylabel("test accuracy (mean of 10 runs)")
    h = [Patch(color=COLS[m], label=LABELS[m]) for m in METHS] + \
        [Line2D([], [], ls="none", marker="D", ms=3, mfc="white", mec="#191919", mew=0.5, label="mean")]
    a1.legend(handles=h, ncol=7, loc="upper left", bbox_to_anchor=(-0.02, -0.2), handlelength=1.2, columnspacing=1.0)
    if title_a:
        a1.set_title(title_a)
    P = {v: size_acc(R, v) for v in ["PFCR@Gc=1", "PFCR@Gc=2", "PFCR@Gc=3", "PFCR", "old:PFC", "SFC", "Chi", "DT",
                                     "DT-d2", "DT-d3"]}
    cx = [P[f"PFCR@Gc={k}"][0] for k in (1, 2, 3)]
    cy = [P[f"PFCR@Gc={k}"][1] for k in (1, 2, 3)]
    a2.plot(cx, cy, color=COLS["PFCR"], lw=0.8, zorder=1)
    pts = pts or [("PFCR@Gc=1", "PFC-R, 1 rule/class", "PFCR", "o"), ("PFCR@Gc=2", "2", "PFCR", "o"),
                  ("PFCR@Gc=3", "3", "PFCR", "o"), ("PFCR", "PFC-R", "PFCR", "*"),
                  ("old:PFC", "two-phase PFC", "old", "o"), ("SFC", "SFC", "SFC", "s"), ("Chi", "Chi-FRBCS", "Chi", "^"),
                  ("DT", "DT", "DT", "P"), ("DT-d2", "DT, depth $\\leq$2", "DT", "P"),
                  ("DT-d3", "DT, depth $\\leq$3", "DT", "P")]
    offs = offs or {}
    for v, lab, mm, mk in pts:
        x, y = P[v]
        a2.plot(x, y, marker=mk, color=COLS[mm], ms=7 if mk == "*" else 5.5, ls="none", mec="white", mew=0.5, zorder=3)
        dx, dy, ha, va = offs.get(v, (5, 0, "left", "center"))
        a2.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, color="#191919", ha=ha, va=va)
    a2.set_xscale("log")
    a2.set_xlim(0.7, 700)
    a2.xaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100, 300]))
    a2.xaxis.set_major_formatter(FixedFormatter(["1", "3", "10", "30", "100", "300"]))
    a2.xaxis.set_minor_locator(NullLocator())
    allc = [P[v][1] for v in P]
    a2.set_ylim(*(ylim_b or (np.floor(min(allc) * 100 - 1) / 100, np.ceil(max(allc) * 100 + 1) / 100)))
    a2.set_xlabel("mean number of conditions (log scale)")
    a2.set_ylabel("mean test accuracy")
    if title_b:
        a2.set_title(title_b)
    a1.text(-0.18, 1.02, "a", transform=a1.transAxes, fontweight="bold", fontsize=9, va="bottom")
    a2.text(-0.25, 1.02, "b", transform=a2.transAxes, fontweight="bold", fontsize=9, va="bottom")
    fig.savefig(out)
    return fig, P, vals


if __name__ == "__main__":
    main(*sys.argv[1:3])
