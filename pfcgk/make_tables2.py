"""Ablation / calibration tables for the paper and per-data-set supplementary tables.

python make_tables2.py RESULTS_DIR OUT_DIR
"""
import os, sys, json
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A
import data
from make_report import LABEL

R = A.load_all(sys.argv[1])
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
KEY = {}
order = [d for d in data.REGISTRY if d in R]

# ------------------------- ablation table -------------------------
ABL = ["PFC", "GKFP-conv", "GK-IR", "GK-conv", "GKx5-IR", "GKx5-conv", "GKFP-alpha", "GKFP-CI", "PFC-full"]
ABL_LAB = {"PFC": "GKFP + IR (proposed)", "GKFP-conv": "GKFP + conv.", "GK-IR": "GK + IR",
           "GK-conv": "GK + conv.", "GKx5-IR": "GK$\\times$5 + IR", "GKx5-conv": "GK$\\times$5 + conv.",
           "GKFP-alpha": "GKFP + IR ($\\alpha$-cut only)", "GKFP-CI": "GKFP + IR (CI only)",
           "PFC-full": "GKFP + IR, full covariance"}
acc, _ = A.mean_table(R, ABL, "acc")
nll, _ = A.mean_table(R, ABL, "nll")
fr = A.friedman(acc[ABL])
wil = {r["other"]: r for r in A.wilcoxon_vs(acc, "PFC", ABL[1:])}
rk_nll, _ = A.avg_ranks(nll[ABL], higher_better=False)
L = ["\\begin{table}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
     "\\caption{Ablation over the 30 data sets: mean test accuracy, average rank among the nine variants (Friedman "
     f"$p={fr['p']:.2f}$), mean log-loss, and wins/ties/losses and Holm-adjusted Wilcoxon $p$ of the proposed design "
     "against each variant. IR: ideal-region consequents; conv.: conventional estimator (\\ref{e:antiga}).}",
     "\\label{tab:ablation}", "\\begin{tabular}{lcccc c}", "\\hline",
     "Variant & Acc. & Rank & Log-loss & W/T/L & $p_{\\mathrm{Holm}}$ \\\\", "\\hline"]
for v in ABL:
    w = wil.get(v)
    wtl = f"{w['wins']}/{w['ties']}/{w['losses']}" if w else "--"
    ph = f"{w['p_holm']:.2f}" if w else "--"
    L.append(f"{ABL_LAB[v]} & {acc[v].mean():.3f} & {fr['ranks'][v]:.2f} & {nll[v].mean():.3f} & {wtl} & {ph} \\\\")
L += ["\\hline", "\\end{tabular}", "\\end{table}"]
open(os.path.join(out, "tab_ablation.tex"), "w").write("\n".join(L) + "\n")
KEY["ablation"] = dict(friedman=fr, wilcoxon=list(wil.values()), nll={v: float(nll[v].mean()) for v in ABL},
                       nll_ranks={v: float(rk_nll[v]) for v in ABL})

# ------------------------- probability quality & size -------------------------
CM = ["PFC", "GK-conv", "SFC", "Chi", "KNN", "SVM", "DT", "DT-d3"]
CM_LAB = {"PFC": "PFC (GKFP + IR)", "GK-conv": "PFC (GK + conv.)", "SFC": "SFC", "Chi": "Chi-FRBCS",
          "KNN": "KNN", "SVM": "SVM", "DT": "DT", "DT-d3": "DT (depth $\\le 3$)"}
tabs = {met: A.mean_table(R, CM, met)[0] for met in ("acc", "brier", "nll", "ece")}
rks = {met: A.avg_ranks(tabs[met][CM], higher_better=(met == "acc"))[0] for met in tabs}
frs = {met: A.friedman(tabs[met][CM], higher_better=(met == "acc")) for met in tabs}
comp = {}
for v in CM:
    nr = A.per_run(R, v, "n_rules"); nc = A.per_run(R, v, "n_cond")
    comp[v] = (np.nanmean([a.mean() for a in nr.values()]) if nr else np.nan,
               np.nanmean([a.mean() for a in nc.values()]) if nc else np.nan)
L = ["\\begin{table}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{2.2pt}",
     "\\caption{Quality of the probability estimates and size of the models: means over the 30 data sets, "
     "average ranks among the eight models in parentheses (lower Brier, log-loss and ECE are better). "
     "Rules: rules or leaves; Cond.: conditions.}",
     "\\label{tab:calib}", "\\begin{tabular}{lcccccc}", "\\hline",
     "Model & Brier & Log-loss & ECE & Acc. & Rules & Cond. \\\\", "\\hline"]
for v in CM:
    nr, nc = comp[v]
    cells = [f"{tabs[m][v].mean():.3f} ({rks[m][v]:.1f})" for m in ("brier", "nll", "ece", "acc")]
    L.append(f"{CM_LAB[v]} & " + " & ".join(cells) + (f" & {nr:.1f} & {nc:.1f}" if np.isfinite(nr) else " & -- & --") + " \\\\")
L += ["\\hline", "\\end{tabular}", "\\end{table}"]
open(os.path.join(out, "tab_calib.tex"), "w").write("\n".join(L) + "\n")
KEY["calib8"] = {met: dict(mean={v: float(tabs[met][v].mean()) for v in CM}, ranks={v: float(rks[met][v]) for v in CM},
                           friedman=frs[met]) for met in tabs}
KEY["calib8_wilcoxon"] = {met: A.wilcoxon_vs(tabs[met], "PFC", [v for v in CM if v != "PFC"], higher_better=(met == "acc"))
                          for met in tabs}
KEY["complexity8"] = {v: [float(x) for x in comp[v]] for v in CM}

# ------------------------- supplementary per-data-set tables -------------------------
def sup_table(variants, labels, metric, proto, caption, nd=3):
    m, s = A.mean_table(R, variants, metric, proto)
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


AB_SHORT = {"PFC": "GKFP+IR", "GKFP-conv": "GKFP+conv", "GK-IR": "GK+IR", "GK-conv": "GK+conv",
            "GKx5-IR": "GK$\\times$5+IR", "GKx5-conv": "GK$\\times$5+conv", "GKFP-alpha": "GKFP+$\\alpha$",
            "GKFP-CI": "GKFP+CI", "PFC-full": "GKFP+IR full"}
MAIN = ["PFC", "SFC", "Chi", "KNN", "SVM", "DT"]
ML = {"PFC": "PFC", "SFC": "SFC", "Chi": "Chi", "KNN": "KNN", "SVM": "SVM", "DT": "DT", "GK-conv": "GK+conv",
      "DT-d3": "DT($\\le$3)", "SVM@d=all": "SVM", "KNN@d=all": "KNN", "DT@d=all": "DT", "SFC@d=all": "SFC",
      "Chi@d=all": "Chi", "PFC@d=all": "PFC", "DT-d2": "DT($\\le$2)"}
parts = []
parts.append(sup_table(ABL, AB_SHORT, "acc", "test",
                       "Ablation: test accuracy, mean (standard deviation) over 10 runs, main protocol."))
for met, nm in (("brier", "Brier score"), ("nll", "log-loss"), ("ece", "expected calibration error")):
    parts.append(sup_table(MAIN + ["GK-conv"], ML, met, "test", f"{nm.capitalize()} on the test sets, mean (standard deviation); lower is better."))
parts.append(sup_table(MAIN + ["GK-conv"], ML, "acc", "refit",
                       "Sensitivity analysis: test accuracy when every selected configuration is refitted on training + validation."))
parts.append(sup_table(["PFC@d=all", "SFC@d=all", "Chi@d=all", "KNN@d=all", "SVM@d=all", "DT@d=all"], ML, "acc", "test",
                       "Reference: test accuracy with all attributes ($d=D$)."))
# complexity per data set
rows = ["\\begin{longtable}{lccccccc}", "\\caption{Mean number of rules (leaves for DT) and, in parentheses, of conditions.}\\\\",
        "\\hline", "Data set & PFC & GK+conv & SFC & Chi & DT & DT($\\le$3) & DT($\\le$2) \\\\", "\\hline\\endhead"]
cv = ["PFC", "GK-conv", "SFC", "Chi", "DT", "DT-d3", "DT-d2"]
nr = {v: A.per_run(R, v, "n_rules") for v in cv}; nc = {v: A.per_run(R, v, "n_cond") for v in cv}
for dset in order:
    rows.append(dset + " & " + " & ".join(f"{nr[v][dset].mean():.1f} ({nc[v][dset].mean():.1f})" for v in cv) + " \\\\")
rows += ["\\hline", "\\end{longtable}"]
parts.append("\n".join(rows))
# selected hyperparameters of the PFC
rows = ["\\begin{longtable}{lcccc}", "\\caption{Hyperparameters selected for the proposed PFC: mean $d$, mean $G/C$, "
        "median $\\lambda$, share of runs with $\\alpha$-cut ideal region, and mean validation minus test accuracy.}\\\\",
        "\\hline", "Data set & $d$ & $G/C$ & $\\lambda$ & $\\alpha$-cut & val.$-$test \\\\", "\\hline\\endhead"]
rows[0] = "\\begin{longtable}{lccccc}"
for dset in order:
    cf = [run["sel"]["PFC"] for run in R[dset]["runs"]]
    rows.append(f"{dset} & {np.mean([c['cfg'][1] for c in cf]):.1f} & {np.mean([c['cfg'][2] / R[dset]['C'] for c in cf]):.1f} & "
                f"{np.median([c['cfg'][3] for c in cf]):g} & {np.mean([c['cfg'][5] == 'alpha' for c in cf]):.1f} & "
                f"{np.mean([c['val_acc'] - c['test']['acc'] for c in cf]):+.3f} \\\\")
rows += ["\\hline", "\\end{longtable}"]
parts.append("\n".join(rows))
open(os.path.join(out, "supp_tables.tex"), "w").write("\n\n".join(parts) + "\n")
json.dump(KEY, open(os.path.join(out, "key_numbers2.json"), "w"), indent=1, default=float)
print(open(os.path.join(out, "tab_ablation.tex")).read())
print(open(os.path.join(out, "tab_calib.tex")).read())
