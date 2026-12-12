"""Tables 2-4 and key_numbers.json of the paper, with FIGS among the compared methods.

Runs make_report_pfcr.main on the PFC-R results merged with the FIGS results (run_figs.py), with FIGS among the main
methods (Table 2, Friedman, Nemenyi, Wilcoxon-Holm, refitting), then rewrites the probability/size table (Table 4)
with FIGS and adds the FIGS-specific numbers. Table 3 (ablation) does not involve FIGS and is unchanged.

python make_report_figs.py PFCR_RESULTS_DIR FIGS_RESULTS_DIR OUT_DIR
"""
import os
import sys
import json
import numpy as np
from scipy.stats import studentized_range
import analyze as A
import merge_figs as MG
import make_report_pfcr as MR
from make_report_ho import bold_best, res_table

MAIN = ["PFCR", "SFC", "Chi", "KNN", "SVM", "DT", "FIGS"]
CM = ["PFCR", "old:PFC", "SFC", "Chi", "FIGS", "KNN", "SVM", "DT", "DT-d3", "DT-d3L"]
CM_LAB = dict(MR.CM_LAB, FIGS="FIGS")
NOSIZE = ("KNN", "SVM")
for _k in (11, 12):         # Nemenyi constants beyond Demsar's table: studentized range quantile / sqrt(2)
    A.Q05.setdefault(_k, float(studentized_range.ppf(0.95, _k, np.inf) / np.sqrt(2)))


def main(resdir, figsdir, out):
    MG.patch_loader(figsdir)
    MR.MAIN = MAIN
    K = MR.main(resdir, out)
    p = os.path.join(out, "tab_main.tex")
    txt = open(p).read().replace("Best of the six compared", "Best of the seven compared")
    txt = txt.replace("\\setlength{\\tabcolsep}{3.2pt}\n\\begin{tabular}", "\\setlength{\\tabcolsep}{2pt}\n\\resizebox{\\textwidth}{!}{\\begin{tabular}")
    txt = txt.replace("\\end{tabular}\n\\end{table*}", "\\end{tabular}}\n\\end{table*}")
    open(p, "w").write(txt)
    R = A.load_all(resdir)
    MR.add_laplace(R)
    # ---------- probability estimates and size (Table 4) ----------
    tabs = {met: A.mean_table(R, CM, met)[0] for met in ("brier", "nll", "ece", "acc")}
    K["calib"] = {}
    for met, t in tabs.items():
        hb = met == "acc"
        rk, _ = A.avg_ranks(t[CM], hb)
        K["calib"][met] = dict(mean={v: float(t[v].mean()) for v in CM}, ranks={v: float(rk[v]) for v in CM},
                               friedman=A.friedman(t[CM], hb), wilcoxon=A.wilcoxon_vs(t, "PFCR", CM[1:], hb))
    comp = {v: dict(rules=float(np.nanmean(A.mean_table(R, [v], "n_rules")[0][v])),
                    cond=float(np.nanmean(A.mean_table(R, [v], "n_cond")[0][v]))) for v in CM if v not in NOSIZE}
    tab = {}
    for v in CM:
        row = [f"{tabs[met][v].mean():.3f} ({K['calib'][met]['ranks'][v]:.1f})" for met in ("brier", "nll", "ece", "acc")]
        row += [f"{comp[v]['rules']:.1f}", f"{comp[v]['cond']:.1f}"] if v in comp else ["--", "--"]
        tab[v] = row
    for j, met in enumerate(("brier", "nll", "ece", "acc")):
        bold_best(tab, CM, j, {v: round(tabs[met][v].mean(), 3) for v in CM}, met == "acc")
    bold_best(tab, CM, 4, {v: (round(comp[v]["rules"], 1) if v in comp else None) for v in CM}, False)
    bold_best(tab, CM, 5, {v: (round(comp[v]["cond"], 1) if v in comp else None) for v in CM}, False)
    res_table(tab, os.path.join(out, "tab_calib.tex"),
              "Quality of the probability estimates and size of the models: means over the 30 data sets, average ranks "
              "among the ten models in parentheses (lower Brier, log-loss and ECE are better); best value per column in "
              "bold. Rules: rules or leaves (summed over the trees for FIGS); Cond.: conditions.", "tab:calib", CM, CM_LAB,
              ["Brier", "Log-loss", "ECE", "Acc.", "Rules", "Cond."])
    K["complexity"] = comp
    # ---------- FIGS specifics ----------
    runs = [run for res in R.values() for run in res["runs"]]
    per = lambda v, key: [np.mean([run["sel"][v]["test"][key] for run in res["runs"]]) for res in R.values()]
    K["figs"] = dict(
        splits=float(np.mean(per("FIGS", "n_splits"))), trees=float(np.mean(per("FIGS", "n_trees"))),
        mrmr=float(np.mean([run["sel"]["FIGS"]["cfg"][-1] == "mrmr" for run in runs])),
        max_rules={str(k): float(np.mean([run["sel"]["FIGS"]["cfg"][2] == k for run in runs])) for k in (5, 10, 20)},
        softmax={met: float(np.mean([np.mean([run["sel"]["FIGS"]["test"]["softmax"][met] for run in res["runs"]])
                                     for res in R.values()])) for met in ("brier", "nll", "ece")})
    m, _ = A.mean_table(R, ["PFCR", "FIGS", "FIGS@d=all", "FIGS-fisher"], "acc")
    K["figs"]["all_attr"] = float(m["FIGS@d=all"].mean())
    K["figs"]["fisher_only"] = float(m["FIGS-fisher"].mean())
    K["figs"]["wilcoxon_pfcr_vs_figs_all"] = A.wilcoxon_vs(m, "PFCR", ["FIGS@d=all"])
    json.dump(K, open(os.path.join(out, "key_numbers.json"), "w"), indent=1, default=float)
    return K


if __name__ == "__main__":
    main(*sys.argv[1:])
