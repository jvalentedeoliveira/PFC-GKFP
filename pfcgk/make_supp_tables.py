"""Supplementary per-data-set tables S1-S9 (PFC-R results merged with the FIGS results of run_figs.py).

python make_supp_tables.py PFCR_RESULTS_DIR SEMANTIC_CSV OUT_TEX [FIGS_RESULTS_DIR]
SEMANTIC_CSV: the fuzzy-set measures written by interpret_pfcr.py (semantic mode).
"""
import sys
import numpy as np
import pandas as pd
import analyze as A
import merge_figs as MG
import data
from make_tables import add_laplace

R = MG.load_merged(sys.argv[1], sys.argv[4] if len(sys.argv) > 4 else None)
add_laplace(R)
sem = pd.read_csv(sys.argv[2])
order = [d for d in data.REGISTRY if d in R]


def sup_table(variants, labels, metric, caption, nd=3, proto="test", size="\\scriptsize"):
    m, s = A.mean_table(R, variants, metric, proto)
    m = m.loc[order]; s = s.loc[order]
    hb = metric == "acc"
    rows = ["{" + size, "\\setlength{\\tabcolsep}{2.5pt}",
            "\\begin{longtable}{l" + "c" * len(variants) + "}", f"\\caption{{{caption}}}\\\\", "\\hline",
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
             "Avg. rank & " + " & ".join(f"{rk[v]:.2f}" for v in variants) + " \\\\", "\\hline", "\\end{longtable}", "}"]
    return "\n".join(rows)


ABL = ["PFCR", "PFCR-noft", "PFCR-nomerge", "PFCR-rho0", "PFCR-GK", "PFCR-all", "PFCR-fisher", "old:PFC", "old:GK-conv"]
AB = {"PFCR": "PFC-R", "PFCR-noft": "no f.-t.", "PFCR-nomerge": "no merge", "PFCR-rho0": "$\\rho=0$",
      "PFCR-GK": "GK init.", "PFCR-all": "all data", "PFCR-fisher": "Fisher", "old:PFC": "two-phase", "old:GK-conv": "2017"}
PM = ["PFCR", "old:PFC", "SFC", "Chi", "FIGS", "KNN", "SVM", "DT", "DT-d3L"]
ML = {"PFCR": "PFC-R", "old:PFC": "two-phase", "SFC": "SFC", "Chi": "Chi", "KNN": "KNN", "SVM": "SVM", "DT": "DT",
      "DT-d3L": "DT($\\le$3)L", "FIGS": "FIGS", "FIGS-fisher": "FIGS", "FIGS@d=all": "FIGS", "SFC-fisher": "SFC", "Chi-fisher": "Chi", "KNN-fisher": "KNN", "SVM-fisher": "SVM",
      "DT-fisher": "DT", "PFCR-fisher": "PFC-R", "old:SVM@d=all": "SVM", "old:KNN@d=all": "KNN", "old:DT@d=all": "DT",
      "old:SFC@d=all": "SFC", "old:Chi@d=all": "Chi"}
MAIN = ["PFCR", "SFC", "Chi", "KNN", "SVM", "DT", "FIGS"]
parts = [sup_table(ABL, AB, "acc", "Ablation of PFC-R: test accuracy, mean (standard deviation) over 10 runs. no f.-t.: "
                   "antecedents from the class-wise clustering, only rule weights and consequents fitted; no merge: without "
                   "merging of similar fuzzy sets; $\\rho=0$: without the sparsity penalty; GK init.: $\\lambda=0$; all data: GKFP "
                   "on all the training data ($G=G_cC$ clusters) instead of within each class; Fisher: "
                   "Fisher-ranked inputs only; two-phase: the GKFP-based PFC with ideal-region consequents and Fisher inputs; "
                   "2017: GK antecedents and the conventional estimator.")]
for met, nm in (("brier", "Brier score"), ("nll", "Log-loss"), ("ece", "Expected calibration error")):
    parts.append(sup_table(PM, ML, met, f"{nm} on the test sets, mean (standard deviation); lower is better. "
                           "DT($\\le$3)L: tree of depth at most 3 with Laplace-smoothed leaf frequencies."))
parts.append(sup_table(MAIN + ["old:PFC"], ML, "acc",
                       "Sensitivity to refitting: test accuracy when the configuration selected on the validation set is "
                       "refitted on training and validation data (75\\%) before testing.", proto="refit"))
parts.append(sup_table(["PFCR-fisher", "SFC-fisher", "Chi-fisher", "KNN-fisher", "SVM-fisher", "DT-fisher", "FIGS-fisher"], ML, "acc",
                       "All methods restricted to Fisher-ranked attributes ($d\\le5$): test accuracy."))
allv = ["old:SFC@d=all", "old:Chi@d=all", "old:KNN@d=all", "old:SVM@d=all", "old:DT@d=all", "FIGS@d=all"]
parts.append(sup_table(allv, ML, "acc", "Reference: test accuracy of the competitors with all attributes ($d=D$)."))
cv = ["PFCR", "old:PFC", "SFC", "Chi", "DT", "DT-d3", "FIGS"]
rows = ["{\\scriptsize", "\\begin{longtable}{lcccccccc}",
        "\\caption{Mean number of rules (leaves for DT) and, in parentheses, of conditions; for PFC-R also the mean number "
        "of distinct fuzzy sets per used attribute; for FIGS, leaves and conditions summed over its trees.}\\\\",
        "\\hline", "Data set & PFC-R & sets & two-phase & SFC & Chi & DT & DT($\\le$3) & FIGS \\\\", "\\hline\\endhead"]
nr = {v: A.per_run(R, v, "n_rules") for v in cv}
nc = {v: A.per_run(R, v, "n_cond") for v in cv}
sp = sem[sem.method == "PFCR"].groupby("dataset").sets.mean()
for dset in order:
    c = [f"{nr[v][dset].mean():.1f} ({nc[v][dset].mean():.1f})" for v in cv]
    rows.append(f"{dset} & {c[0]} & {sp[dset]:.1f} & " + " & ".join(c[1:7]) + " \\\\")
rows += ["\\hline", "\\end{longtable}", "}"]
parts.append("\n".join(rows))
rows = ["{\\scriptsize", "\\begin{longtable}{lcccccc}",
        "\\caption{Hyperparameters selected for PFC-R: mean $d$, share of runs with mRMR inputs, mean rules per class "
        "$G_c$, share with a focal point ($\\lambda=0.1$), share in which the sparsity penalty is in effect ($\\rho>0$ "
        "selected and the safeguard not triggered), and mean validation minus test accuracy.}\\\\",
        "\\hline", "Data set & $d$ & mRMR & $G_c$ & $\\lambda>0$ & $\\rho>0$ & Val.$-$test \\\\", "\\hline\\endhead"]
for dset in order:
    cf = [run["sel"]["PFCR"] for run in R[dset]["runs"]]
    rows.append(f"{dset} & {np.mean([c['cfg'][1] for c in cf]):.1f} & {np.mean([c['cfg'][7] == 'mrmr' for c in cf]):.1f} & "
                f"{np.mean([c['cfg'][2] for c in cf]):.1f} & {np.mean([c['cfg'][3] > 0 for c in cf]):.1f} & "
                f"{np.mean([c['cfg'][4] > 0 and not c['test'].get('safeguarded', False) for c in cf]):.1f} & "
                f"{np.mean([c['val_acc'] - c['test']['acc'] for c in cf]):+.3f} \\\\")
rows += ["\\hline", "\\end{longtable}", "}"]
parts.append("\n".join(rows))
open(sys.argv[3], "w").write("\n\n".join(parts) + "\n")
print("ok", len(parts))
