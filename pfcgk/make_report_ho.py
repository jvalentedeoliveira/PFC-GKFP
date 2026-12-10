"""Tables, statistics and key numbers for the hold-out experiment (main protocol).

python make_report_ho.py RESULTS_DIR OUT_DIR [CV_RESULTS_DIR]
"""
import os, sys, json
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A
import data
from make_report import tex_main_table, LABEL

MAIN = ["PFC", "SFC", "Chi", "KNN", "SVM", "DT"]
ABL = ["PFC", "GKFP-conv", "GK-IR", "GK-conv", "GKFP-alpha", "GKFP-CI", "PFC-full"]
ABL_LAB = {"PFC": "GKFP + IR (proposed)", "GKFP-conv": "GKFP + conv.", "GK-IR": "GK + IR",
           "GK-conv": "GK + conv.", "GKFP-alpha": "GKFP + IR ($\\alpha$-cut only)",
           "GKFP-CI": "GKFP + IR (CI only)", "PFC-full": "GKFP + IR, full covariance"}
CM = ["PFC", "GK-conv", "SFC", "Chi", "KNN", "SVM", "DT", "DT-d3"]
CM_LAB = {"PFC": "PFC (GKFP + IR)", "GK-conv": "PFC (GK + conv.)", "SFC": "SFC", "Chi": "Chi-FRBCS",
          "KNN": "KNN", "SVM": "SVM", "DT": "DT", "DT-d3": "DT (depth $\\le 3$)"}


def bold_best(tab, rows, col, values, higher_better):
    """Bold the cell(s) of column col whose value, at the displayed precision, is the best."""
    vals = {r: values[r] for r in rows if values.get(r) is not None and np.isfinite(values[r])}
    if not vals:
        return
    best = max(vals.values()) if higher_better else min(vals.values())
    for r, v in vals.items():
        if abs(v - best) < 5e-4:
            tab[r][col] = "\\textbf{" + tab[r][col] + "}"



def res_table(tab, out, caption, label, rows, lab, cols):
    L = ["\\begin{table}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
         f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{l" + "c" * len(cols) + "}",
         "\\hline", " & ".join(["Variant" if label == "tab:ablation" else "Model"] + cols) + " \\\\", "\\hline"]
    for r in rows:
        L.append(lab[r] + " & " + " & ".join(tab[r]) + " \\\\")
    L += ["\\hline", "\\end{tabular}}", "\\end{table}"]
    open(out, "w").write("\n".join(L) + "\n")


def main(resdir, out, holdout=None):
    os.makedirs(out, exist_ok=True)
    R = A.load_all(resdir)
    K = dict(n_datasets=len(R))
    # ---------- accuracy ----------
    allv = list(dict.fromkeys(MAIN + ABL + ["DT-d2", "DT-d3", "SVM@d=all", "KNN@d=all", "DT@d=all", "SFC@d=all", "Chi@d=all", "PFC@d=all", "GK-conv@d=all"]))
    m, s = A.mean_table(R, allv, "acc")
    m.to_csv(os.path.join(out, "acc_mean.csv")); s.to_csv(os.path.join(out, "acc_sd.csv"))
    tex_main_table(m, s, os.path.join(out, "tab_main.tex"),
                   "Test accuracy, mean (standard deviation) over 10 runs. Every method selects $d\\le 5$ attributes and its "
                   "hyperparameters on a validation set (25\\% of the data) after fitting on a training set (50\\%), and is tested as fitted. "
                   "Best of the six compared methods in bold. The last column (SVM, all attributes) is a reference and is not ranked.",
                   "tab:main", MAIN, ref_cols=["SVM@d=all"])
    K["mean_acc"] = {c: float(m[c].mean()) for c in allv}
    K["friedman_acc"] = A.friedman(m[MAIN])
    K["wilcoxon_acc"] = A.wilcoxon_vs(m, "PFC", MAIN[1:])
    K["wilcoxon_ref"] = A.wilcoxon_vs(m, "PFC", ["SVM@d=all", "DT-d3", "DT-d2", "GK-conv"])
    gaps = (m["SVM"] - m["PFC"]).sort_values(ascending=False)
    K["largest_gaps_svm"] = {k: float(v) for k, v in gaps.head(6).items()}
    K["pfc_best_on"] = [d for d in m.index if m.loc[d, "PFC"] >= m.loc[d, MAIN].max() - 5e-4]
    K["pfc_sd0"] = [d for d in m.index if s.loc[d, "PFC"] < 1e-9]
    # ---------- ablation ----------
    fa = A.friedman(m[ABL]); K["friedman_abl"] = fa
    wa = {r["other"]: r for r in A.wilcoxon_vs(m, "PFC", ABL[1:])}; K["wilcoxon_abl"] = list(wa.values())
    pairs = [("GKFP-conv", "GK-conv"), ("PFC", "GK-IR"), ("GK-IR", "GK-conv"), ("PFC", "GKFP-conv"),
             ("GKFP-alpha", "GKFP-CI"), ("PFC", "PFC-full"), ("PFC", "GK-conv")]
    K["ablation_pairs"] = [dict(a=a, **A.wilcoxon_vs(m, a, [b])[0]) for a, b in pairs]
    nll, _ = A.mean_table(R, ABL, "nll")
    tab = {v: [f"{m[v].mean():.3f}", f"{fa['ranks'][v]:.2f}", f"{nll[v].mean():.3f}",
               (f"{wa[v]['wins']}/{wa[v]['ties']}/{wa[v]['losses']}" if v in wa else "--"),
               (f"{wa[v]['p_holm']:.2f}" if v in wa else "--")] for v in ABL}
    bold_best(tab, ABL, 0, {v: round(m[v].mean(), 3) for v in ABL}, True)
    bold_best(tab, ABL, 1, {v: round(fa["ranks"][v], 2) for v in ABL}, False)
    bold_best(tab, ABL, 2, {v: round(nll[v].mean(), 3) for v in ABL}, False)
    res_table(tab, os.path.join(out, "tab_ablation.tex"),
              "Ablation over the 30 data sets: mean test accuracy, average rank among the seven variants (Friedman "
              f"$p={fa['p']:.2f}$), mean log-loss, and wins/ties/losses and Holm-adjusted Wilcoxon $p$ of the proposed design "
              "against each variant. Best value per column in bold. IR: ideal-region consequents; conv.: conventional estimator (\\ref{e:antiga}).",
              "tab:ablation", ABL, ABL_LAB, ["Acc.", "Rank", "Log-loss", "W/T/L", "$p_{\\mathrm{Holm}}$"])
    K["nll_abl"] = {v: float(nll[v].mean()) for v in ABL}
    # ---------- probability quality & size ----------
    tabs = {met: A.mean_table(R, CM, met)[0] for met in ("acc", "brier", "nll", "ece")}
    rks = {met: A.avg_ranks(tabs[met][CM], higher_better=(met == "acc"))[0] for met in tabs}
    K["calib"] = {met: dict(mean={v: float(tabs[met][v].mean()) for v in CM}, ranks={v: float(rks[met][v]) for v in CM},
                            friedman=A.friedman(tabs[met][CM], higher_better=(met == "acc")),
                            wilcoxon=A.wilcoxon_vs(tabs[met], "PFC", CM[1:], higher_better=(met == "acc"))) for met in tabs}
    comp = {}
    for v in CM + ["GKFP-conv", "DT-d2"] + [f"PFC@G={k}C" for k in (1, 2, 3, 4)] + [f"SFC@G={k}C" for k in (1, 2, 3, 4)]:
        nr = A.per_run(R, v, "n_rules"); nc = A.per_run(R, v, "n_cond")
        acc_v = A.mean_table(R, [v], "acc")[0].iloc[:, 0].mean()
        comp[v] = dict(rules=float(np.nanmean([a.mean() for a in nr.values()])) if nr else float("nan"),
                       cond=float(np.nanmean([a.mean() for a in nc.values()])) if nc else float("nan"), acc=float(acc_v))
    K["complexity"] = comp
    tab = {}
    for v in CM:
        cells = [f"{tabs[met][v].mean():.3f} ({rks[met][v]:.1f})" for met in ("brier", "nll", "ece", "acc")]
        nr, nc = comp[v]["rules"], comp[v]["cond"]
        cells += [f"{nr:.1f}", f"{nc:.1f}"] if np.isfinite(nr) else ["--", "--"]
        tab[v] = cells
    for j, met in enumerate(("brier", "nll", "ece", "acc")):
        bold_best(tab, CM, j, {v: round(tabs[met][v].mean(), 3) for v in CM}, met == "acc")
    bold_best(tab, CM, 4, {v: (round(comp[v]["rules"], 1) if np.isfinite(comp[v]["rules"]) else None) for v in CM}, False)
    bold_best(tab, CM, 5, {v: (round(comp[v]["cond"], 1) if np.isfinite(comp[v]["cond"]) else None) for v in CM}, False)
    res_table(tab, os.path.join(out, "tab_calib.tex"),
              "Quality of the probability estimates and size of the models: means over the 30 data sets, average ranks "
              "among the eight models in parentheses (lower Brier, log-loss and ECE are better); best value per column in bold. "
              "Rules: rules or leaves; Cond.: conditions.",
              "tab:calib", CM, CM_LAB, ["Brier", "Log-loss", "ECE", "Acc.", "Rules", "Cond."])
    # ---------- selected hyperparameters ----------
    sel = lambda v, i: [run["sel"][v]["cfg"][i] for res in R.values() for run in res["runs"]]
    K["sel"] = dict(
        d={v: float(np.mean(sel(v, 1))) for v in MAIN + ["GK-conv"]},
        lam={str(k): float(np.mean(np.array(sel("PFC", 3)) == k)) for k in sorted(set(sel("PFC", 3)))},
        ir={k: float(np.mean(np.array(sel("PFC", 5)) == k)) for k in ("alpha", "ci")},
        irpar={f"{a}{b}": float(np.mean([(x, y) == (a, b) for x, y in zip(sel("PFC", 5), sel("PFC", 6))]))
               for a, b in sorted(set(zip(sel("PFC", 5), sel("PFC", 6))))},
        GC={str(k): float(np.mean(np.array([run["sel"]["PFC"]["cfg"][2] / res["C"] for res in R.values() for run in res["runs"]]) == k)) for k in (1, 2, 3, 4)},
        lam_conv={str(k): float(np.mean(np.array(sel("GKFP-conv", 3)) == k)) for k in sorted(set(sel("GKFP-conv", 3)))},
        knn_k={str(k): float(np.mean(np.array(sel("KNN", 2)) == k)) for k in sorted(set(sel("KNN", 2)))},
        svm_C={str(k): float(np.mean(np.array(sel("SVM", 2)) == k)) for k in sorted(set(sel("SVM", 2)))},
        svm_g={str(k): float(np.mean(np.array(sel("SVM", 3)) == k)) for k in sorted(set(sel("SVM", 3)))},
        chi_L={str(k): float(np.mean(np.array(sel("Chi", 2)) == k)) for k in sorted(set(sel("Chi", 2)))},
        sfc_GC={str(k): float(np.mean(np.array([run["sel"]["SFC"]["cfg"][2] / res["C"] for res in R.values() for run in res["runs"]]) == k)) for k in (1, 2, 3, 4)},
    )
    K["val_minus_test"] = {v: float(np.mean([run["sel"][v]["val_acc"] - run["sel"][v]["test"]["acc"]
                                            for res in R.values() for run in res["runs"]])) for v in MAIN}
    # ---------- accuracy by number of attributes ----------
    K["trade_d"] = {}
    for meth in MAIN:
        K["trade_d"][meth] = {}
        for dd in (2, 3, 4, 5, "all"):
            mm, _ = A.mean_table(R, [f"{meth}@d={dd}"], "acc")
            K["trade_d"][meth][str(dd)] = dict(mean=float(mm.iloc[:, 0].mean()), median=float(mm.iloc[:, 0].median()))
    # ---------- sensitivity: refit on training + validation, and 5-fold CV (previous revision) ----------
    mr, _ = A.mean_table(R, MAIN + ["GK-conv"], "acc", "refit")
    K["refit"] = dict(mean={c: float(mr[c].mean()) for c in MAIN + ["GK-conv"]}, friedman=A.friedman(mr[MAIN]),
                      wilcoxon=A.wilcoxon_vs(mr, "PFC", MAIN[1:] + ["GK-conv"]),
                      change={c: float((mr[c] - m[c]).mean()) for c in MAIN})
    mr.to_csv(os.path.join(out, "acc_refit_mean.csv"))
    if holdout:
        H = A.load_all(holdout)
        mh, _ = A.mean_table(H, MAIN, "acc")
        K["cv5"] = dict(mean={c: float(mh[c].mean()) for c in MAIN}, friedman=A.friedman(mh[MAIN]),
                        wilcoxon=A.wilcoxon_vs(mh, "PFC", MAIN[1:]))
        mh.to_csv(os.path.join(out, "acc_cv5_mean.csv"))
    json.dump(K, open(os.path.join(out, "key_numbers.json"), "w"), indent=1, default=float)
    return K


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
