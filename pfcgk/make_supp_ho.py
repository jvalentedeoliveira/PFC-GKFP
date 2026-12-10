"""Supplementary per-data-set tables for the CV experiment.

python make_supp_cv.py RESULTS_CV_DIR HOLDOUT_DIR OUT_TEX
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A
import data

R = A.load_all(sys.argv[1])
H = A.load_all(sys.argv[2])
order = [d for d in data.REGISTRY if d in R]


def sup_table(RR, variants, labels, metric, caption, nd=3, proto="test"):
    m, s = A.mean_table(RR, variants, metric, proto)
    m = m.loc[order]; s = s.loc[order]
    hb = metric == "acc"
    rows = ["\\begin{longtable}{l" + "c" * len(variants) + "}", f"\\caption{{{caption}}}\\\\", "\\hline",
            "Data set & " + " & ".join(labels[v] for v in variants) + " \\\\", "\\hline\\endhead"]
    for dset in order:
        best = m.loc[dset].max() if hb else m.loc[dset].min()
        cells = []
        for v in variants:
            t = f"{m.loc[dset, v]:.{nd}f} ({s.loc[dset, v]:.{nd}f})"
            cells.append("\\textbf{" + t + "}" if abs(m.loc[dset, v] - best) < 0.5 * 10 ** -nd else t)
        rows.append(f"{dset} & " + " & ".join(cells) + " \\\\")
    rk, _ = A.avg_ranks(m[variants], hb)
    rows += ["\\hline", "Mean & " + " & ".join(f"{m[v].mean():.{nd}f}" for v in variants) + " \\\\",
             "Avg. rank & " + " & ".join(f"{rk[v]:.2f}" for v in variants) + " \\\\", "\\hline", "\\end{longtable}"]
    return "\n".join(rows)


ABL = ["PFC", "GKFP-conv", "GK-IR", "GK-conv", "GKFP-alpha", "GKFP-CI", "PFC-full"]
AB = {"PFC": "GKFP+IR", "GKFP-conv": "GKFP+conv", "GK-IR": "GK+IR", "GK-conv": "GK+conv", "GKFP-alpha": "GKFP+$\\alpha$",
      "GKFP-CI": "GKFP+CI", "PFC-full": "GKFP+IR full"}
MAIN = ["PFC", "SFC", "Chi", "KNN", "SVM", "DT"]
ML = {"PFC": "PFC", "SFC": "SFC", "Chi": "Chi", "KNN": "KNN", "SVM": "SVM", "DT": "DT", "GK-conv": "GK+conv",
      "SVM@d=all": "SVM", "KNN@d=all": "KNN", "DT@d=all": "DT", "SFC@d=all": "SFC", "Chi@d=all": "Chi", "PFC@d=all": "PFC"}
parts = [sup_table(R, ABL, AB, "acc", "Ablation: test accuracy, mean (standard deviation) over 10 runs.")]
for met, nm in (("brier", "Brier score"), ("nll", "Log-loss"), ("ece", "Expected calibration error")):
    parts.append(sup_table(R, MAIN + ["GK-conv"], ML, met, f"{nm} on the test sets, mean (standard deviation); lower is better."))
parts.append(sup_table(R, MAIN, ML, "acc",
                       "Sensitivity to refitting: test accuracy when the configuration selected on the validation set is "
                       "refitted on training and validation data (75\\%) before testing.", proto="refit"))
parts.append(sup_table(H, MAIN, ML, "acc",
                       "Sensitivity to the tuning protocol: test accuracy when the hyperparameters of every method are selected "
                       "with single-start clustering, by stratified 5-fold cross-validation on training and validation data (75\\%), with the same grids, and the "
                       "selected configuration is refitted on those data."))
parts.append(sup_table(R, ["PFC@d=all", "SFC@d=all", "Chi@d=all", "KNN@d=all", "SVM@d=all", "DT@d=all"], ML, "acc",
                       "Reference: test accuracy with all attributes ($d=D$); for the PFC with $D>5$ a coarser grid "
                       "($G\\in\\{C,2C\\}$, $\\lambda\\in\\{0.02,0.1,0.5\\}$, diagonal antecedents) was used."))
rows = ["\\begin{longtable}{lccccccc}", "\\caption{Mean number of rules (leaves for DT) and, in parentheses, of conditions.}\\\\",
        "\\hline", "Data set & PFC & GK+conv & SFC & Chi & DT & DT($\\le$3) & DT($\\le$2) \\\\", "\\hline\\endhead"]
cv = ["PFC", "GK-conv", "SFC", "Chi", "DT", "DT-d3", "DT-d2"]
nr = {v: A.per_run(R, v, "n_rules") for v in cv}; nc = {v: A.per_run(R, v, "n_cond") for v in cv}
for dset in order:
    rows.append(dset + " & " + " & ".join(f"{nr[v][dset].mean():.1f} ({nc[v][dset].mean():.1f})" for v in cv) + " \\\\")
rows += ["\\hline", "\\end{longtable}"]
parts.append("\n".join(rows))
rows = ["\\begin{longtable}{lccccc}", "\\caption{Hyperparameters selected for the proposed PFC: mean $d$, mean $G/C$, "
        "median $\\lambda$, share of runs with an $\\alpha$-cut ideal region, and mean validation minus test accuracy.}\\\\",
        "\\hline", "Data set & $d$ & $G/C$ & $\\lambda$ & $\\alpha$-cut & Val.$-$test \\\\", "\\hline\\endhead"]
for dset in order:
    cf = [run["sel"]["PFC"] for run in R[dset]["runs"]]
    rows.append(f"{dset} & {np.mean([c['cfg'][1] for c in cf]):.1f} & {np.mean([c['cfg'][2] / R[dset]['C'] for c in cf]):.1f} & "
                f"{np.median([c['cfg'][3] for c in cf]):g} & {np.mean([c['cfg'][5] == 'alpha' for c in cf]):.1f} & "
                f"{np.mean([c['val_acc'] - c['test']['acc'] for c in cf]):+.3f} \\\\")
rows += ["\\hline", "\\end{longtable}"]
parts.append("\n".join(rows))
open(sys.argv[3], "w").write("\n\n".join(parts) + "\n")
print("ok", len(parts))
