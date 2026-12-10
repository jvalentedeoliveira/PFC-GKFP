"""Fig. 2 of the paper (labels and offsets used for the manuscript); prints the numbers quoted in Section 5.4.

python make_fig2_pfcr.py RESULTS_DIR OUT_PDF
"""
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import fig2_tradeoff_pfcr as F

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})

PTS = [("PFCR@Gc=1", "", "PFCR", "o"), ("PFCR@Gc=2", "$G_c=1,2,3$", "PFCR", "o"), ("PFCR@Gc=3", "", "PFCR", "o"),
       ("PFCR", "PFC-R", "PFCR", "*"), ("old:PFC", "two-phase PFC", "old", "o"), ("SFC", "SFC", "SFC", "s"),
       ("Chi", "Chi-FRBCS", "Chi", "^"), ("DT", "DT", "DT", "P"), ("DT-d2", "DT, depth $\\leq2$", "DT", "P"),
       ("DT-d3", "DT, depth $\\leq3$", "DT", "P")]
PTS[0], PTS[1] = ("PFCR@Gc=1", "$G_c=1,2,3$", "PFCR", "o"), ("PFCR@Gc=2", "", "PFCR", "o")
OFFS = {"PFCR": (2, 8, "center", "bottom"), "PFCR@Gc=1": (0, -7, "center", "top"), "Chi": (0, 7, "center", "bottom"),
        "DT": (-6, 0, "right", "center")}


def main(resdir, out):
    fig, P, vals = F.main(resdir, out, pts=PTS, offs=OFFS, title_a="SFC and Chi-FRBCS lose accuracy with all attributes",
                          title_b="PFC-R: most accurate of these models", ylim_b=(0.74, 0.815))
    K = {"size_acc": {v: dict(cond=float(c), acc=float(a)) for v, (c, a) in P.items()},
         "by_d": {f"{m}@{dd}": float(np.mean(v)) for (m, dd), v in vals.items()}}
    return K


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1], sys.argv[2]), indent=1))
