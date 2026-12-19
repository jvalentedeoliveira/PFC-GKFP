"""Fig. 1 of the paper and the numbers of its accuracy--size section (Section 5.4).

Mean test accuracy against the mean number of conditions of the rule-based models and trees (d <= 5; FIGS: conditions
summed over its trees), PFC-R also with G_c fixed at 1, 2 and 3. Prints, as JSON, the coordinates of every point
(size_acc) and, for a fixed number d of selected attributes, each method's mean test accuracy over the 30 data sets
(by_d; 'all' = all attributes), which the text quotes.

python make_fig1.py PFCR_RESULTS_DIR OUT_PDF FIGS_RESULTS_DIR > fig1_numbers.json
"""
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
import merge_figs as MG

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
                     "axes.titlelocation": "left", "savefig.bbox": "tight", "savefig.dpi": 400, "pdf.fonttype": 42})
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})
METHS = ["PFCR", "SFC", "Chi", "FIGS", "DT", "KNN", "SVM"]
COLS = {"PFCR": "#1b3f8b", "SFC": "#b0835f", "Chi": "#4f7a4f", "KNN": "#8c4a55", "SVM": "#958aa6", "DT": "#76655f",
        "old": "#6f9fd8", "FIGS": "#e0603a"}
DS = [2, 3, 4, 5, "all"]
PTS = [("PFCR@Gc=1", "$G_c=1,2,3$", "PFCR", "o"), ("PFCR@Gc=2", "", "PFCR", "o"), ("PFCR@Gc=3", "", "PFCR", "o"),
       ("PFCR", "PFC-R", "PFCR", "*"), ("old:PFC", "two-phase PFC", "old", "o"), ("SFC", "SFC", "SFC", "s"),
       ("Chi", "Chi-FRBCS", "Chi", "^"), ("FIGS", "FIGS", "FIGS", "D"), ("DT", "DT", "DT", "P"),
       ("DT-d2", "DT, depth $\\leq2$", "DT", "P"), ("DT-d3", "DT, depth $\\leq3$", "DT", "P")]
OFFS = {"PFCR": (2, 8, "center", "bottom"), "PFCR@Gc=1": (0, -7, "center", "top"), "Chi": (0, 7, "center", "bottom"),
        "DT": (0, 6, "center", "bottom"), "FIGS": (0, -7, "center", "top"), "old:PFC": (-5, 0, "right", "center"),
        "DT-d2": (5, 0, "left", "center"), "DT-d3": (5, 0, "left", "center")}


def size_acc(R, v):
    """Mean over the data sets of the mean test accuracy and of the mean number of conditions of variant v."""
    acc = np.mean([np.mean([run["sel"][v]["test"]["acc"] for run in res["runs"]]) for res in R.values()])
    cond = np.mean([np.mean([run["sel"][v]["test"]["n_cond"] for run in res["runs"]]) for res in R.values()])
    return cond, acc


def fixed_d(R, m, dd):
    """Mean test accuracy per data set of method m with d = dd selected attributes ('all' = all attributes)."""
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


def main(resdir, out, figsdir):
    R = MG.load_merged(resdir, figsdir)
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    P = {v: size_acc(R, v) for v, *_ in PTS}
    cx = [P[f"PFCR@Gc={g}"][0] for g in (1, 2, 3)]
    cy = [P[f"PFCR@Gc={g}"][1] for g in (1, 2, 3)]
    ax.plot(cx, cy, color=COLS["PFCR"], lw=0.8, zorder=1)
    for v, lab, mm, mk in PTS:
        x, y = P[v]
        ax.plot(x, y, marker=mk, color=COLS[mm], ms=7 if mk == "*" else (4.5 if mk == "D" else 5.5), ls="none",
                mec="white", mew=0.5, zorder=3)
        dx, dy, ha, va = OFFS.get(v, (5, 0, "left", "center"))
        ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, color="#191919", ha=ha, va=va)
    ax.set_xscale("log")
    ax.set_xlim(0.7, 900)
    ax.xaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100, 300]))
    ax.xaxis.set_major_formatter(FixedFormatter(["1", "3", "10", "30", "100", "300"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0.74, 0.815)
    ax.set_xlabel("mean number of conditions (log scale)")
    ax.set_ylabel("mean test accuracy")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    vals = {(m, dd): fixed_d(R, m, dd) for m in METHS for dd in DS}
    K = {"size_acc": {v: dict(cond=float(c), acc=float(a)) for v, (c, a) in P.items()},
         "by_d": {f"{m}@{dd}": float(np.mean(v)) for (m, dd), v in vals.items()}}
    return fig, K


if __name__ == "__main__":
    _, K = main(sys.argv[1], sys.argv[2], sys.argv[3])
    print(json.dumps(K, indent=1))
