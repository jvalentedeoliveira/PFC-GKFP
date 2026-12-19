"""Tables 2-3 of the paper, supplementary Table S10 and key_numbers.json (every statistic quoted in Section 5).

Reads the PFC-R results (run_pfcr.py, with the all-data ablation merged in by merge_all_init.py) merged with the FIGS
results (run_figs.py) and writes to OUT_DIR:
  tab_main.tex      test accuracy per data set of the seven compared methods; tab_main_supp.tex: the same as
                    supplementary Table S10
  tab_ablation.tex  ablation of PFC-R and the earlier designs (Table 2)
  tab_calib.tex     probability estimates and size of the ten models (Table 3)
  acc_mean.csv      mean test accuracy per data set and variant
  key_numbers.json  Friedman, Nemenyi and Wilcoxon-Holm statistics, safeguard counts, selections, refitting, FIGS

python make_tables.py PFCR_RESULTS_DIR FIGS_RESULTS_DIR OUT_DIR
"""
import os
import sys
import json
import numpy as np
from scipy.stats import studentized_range
import analyze as A
import data
import merge_figs as MG

MAIN = ["PFCR", "SFC", "Chi", "KNN", "SVM", "DT", "FIGS"]
ABL = ["PFCR", "PFCR-noft", "PFCR-nomerge", "PFCR-rho0", "PFCR-GK", "PFCR-all", "PFCR-fisher", "old:PFC", "old:GK-conv"]
ABL_LAB = {"PFCR": "PFC-R (proposed)", "PFCR-noft": "no joint fine-tuning", "PFCR-nomerge": "no merging",
           "PFCR-rho0": "no sparsity penalty ($\\rho=0$)", "PFCR-GK": "GK initialization ($\\lambda=0$)", "PFCR-all": "GKFP on all data, not per class",
           "PFCR-fisher": "Fisher inputs only", "old:PFC": "two-phase GKFP design",
           "old:GK-conv": "two-phase GK design (2017)"}
CM = ["PFCR", "old:PFC", "SFC", "Chi", "FIGS", "KNN", "SVM", "DT", "DT-d3", "DT-d3L"]
CM_LAB = {"PFCR": "PFC-R", "old:PFC": "two-phase GKFP PFC", "SFC": "SFC", "Chi": "Chi-FRBCS", "KNN": "KNN",
          "SVM": "SVM", "DT": "DT", "DT-d3": "DT (depth $\\le 3$)", "DT-d3L": "DT (depth $\\le 3$, Laplace)", "FIGS": "FIGS"}
LABEL = {"SFC": "SFC", "Chi": "Chi-FRBCS", "KNN": "KNN", "SVM": "SVM", "DT": "DT"}
NOSIZE = ("KNN", "SVM")
for _k in (11, 12):         # Nemenyi constants beyond Demsar's table: studentized range quantile / sqrt(2)
    A.Q05.setdefault(_k, float(studentized_range.ppf(0.95, _k, np.inf) / np.sqrt(2)))


def tex_p(p):
    if p >= 0.001:
        return f"{p:.2g}"
    m, e = f"{p:.1e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def add_laplace(R):
    """Add the variant DT-d3L: the selected DT (depth <= 3) with Laplace-smoothed leaf probabilities."""
    for res in R.values():
        for run in res["runs"]:
            s = run["sel"]["DT-d3"]
            t = dict(s["test"]["laplace"], n_rules=s["test"]["n_rules"], n_cond=s["test"]["n_cond"])
            rf = dict(s["refit"]["laplace"], n_rules=s["refit"]["n_rules"], n_cond=s["refit"]["n_cond"])
            run["sel"]["DT-d3L"] = dict(cfg=s["cfg"], val_acc=s["val_acc"], test=t, refit=rf)


def tex_main_table(m, s, out, caption, label, cols, ref_cols=()):
    order = list(data.REGISTRY.keys())
    m = m.loc[[d for d in order if d in m.index]]
    s = s.loc[m.index]
    lines = []
    allc = list(cols) + list(ref_cols)
    lines.append("\\begin{table*}[!t]\n\\centering\n\\scriptsize")
    lines.append(f"\\caption{{{caption}}}\n\\label{{{label}}}")
    lines.append("\\setlength{\\tabcolsep}{2pt}")
    lines.append("\\resizebox{\\textwidth}{!}{\\begin{tabular}{l" + "c" * len(cols) + ("|" + "c" * len(ref_cols) if ref_cols else "") + "}\n\\hline")
    lines.append("Data set & " + " & ".join(LABEL.get(c, c) for c in allc) + " \\\\\n\\hline")
    for dset in m.index:
        best = m.loc[dset, list(cols)].max()
        cells = []
        for c in allc:
            v, sd = m.loc[dset, c], s.loc[dset, c]
            txt = f"{v:.3f} ({sd:.3f})"
            if c in cols and abs(v - best) < 5e-4:
                txt = "\\textbf{" + txt + "}"
            cells.append(txt)
        lines.append(f"{dset} & " + " & ".join(cells) + " \\\\")
    lines.append("\\hline")
    rk, _ = A.avg_ranks(m[list(cols)])
    lines.append("Mean & " + " & ".join(f"{m[c].mean():.3f}" for c in allc) + " \\\\")
    lines.append("Avg. rank & " + " & ".join(f"{rk[c]:.2f}" for c in cols) + (" & " + " & ".join("--" for _ in ref_cols) if ref_cols else "") + " \\\\")
    lines.append("\\hline\n\\end{tabular}}\n\\end{table*}")
    txt = "\n".join(lines) + "\n"
    open(out, "w").write(txt.replace("PFCR", "PFC-R").replace("old:SVM@d=all", "SVM (all attr.)"))


def supp_version(src, dst):
    """The same table as supplementary Table S10 (numbered S10, one page, its own caption, no label)."""
    t = open(src).read()
    for a, b in [("\\begin{table*}[!t]\n\\centering\n\\scriptsize", "\\setcounter{table}{9}\n\\begin{table}[p]\n\\centering\n\\small"),
                 ("\\caption{Test accuracy, mean", "\\caption{Test accuracy of the seven methods compared in Section 5.1 of the paper, mean"),
                 ("\\label{tab:main}\n", ""),
                 ("\\resizebox{\\textwidth}", "\\resizebox{0.68\\textwidth}"),
                 ("\\end{table*}", "\\end{table}")]:
        assert a in t, a
        t = t.replace(a, b)
    open(dst, "w").write(t)


def bold_best(tab, rows, col, values, higher_better):
    """Bold the cell(s) of column col whose value, at the displayed precision, is the best."""
    vals = {r: values[r] for r in rows if values.get(r) is not None and np.isfinite(values[r])}
    if not vals:
        return
    best = max(vals.values()) if higher_better else min(vals.values())
    for r, v in vals.items():
        if abs(v - best) < 5e-4:
            tab[r][col] = "\\textbf{" + tab[r][col] + "}"


def res_table(tab, out, caption, label, rows, lab, cols, commented=()):
    """LaTeX table of `rows`; the rows in `commented` are written as LaTeX comments (ranked but not shown)."""
    L = ["\\begin{table}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
         f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{l" + "c" * len(cols) + "}",
         "\\hline", " & ".join(["Variant" if label == "tab:ablation" else "Model"] + cols) + " \\\\", "\\hline"]
    for r in rows:
        L.append(("%" if r in commented else "") + lab[r] + " & " + " & ".join(tab[r]) + " \\\\")
    L += ["\\hline", "\\end{tabular}}", "\\end{table}"]
    open(out, "w").write("\n".join(L) + "\n")


def main(resdir, figsdir, out):
    os.makedirs(out, exist_ok=True)
    R = MG.load_merged(resdir, figsdir)
    add_laplace(R)
    K = dict(n_datasets=len(R))
    allv = list(dict.fromkeys(MAIN + ABL + CM + ["DT-d2", "old:SVM@d=all"]))
    m, s = A.mean_table(R, allv, "acc")
    K["mean_acc"] = {v: float(m[v].mean()) for v in allv}
    # ---------- accuracy of the seven compared methods (Table S10) ----------
    tex_main_table(m, s, os.path.join(out, "tab_main.tex"),
                   "Test accuracy, mean (standard deviation) over 10 runs. Every method selects $d\\le5$ attributes (by Fisher "
                   "score or mRMR) and its hyperparameters on a validation set (25\\% of the data) after fitting on a training "
                   "set (50\\%), and is tested as fitted. Best of the seven compared methods in bold. The last column (SVM, all "
                   "attributes) is a reference and is not ranked.", "tab:main", MAIN, ref_cols=["old:SVM@d=all"])
    supp_version(os.path.join(out, "tab_main.tex"), os.path.join(out, "tab_main_supp.tex"))
    K["friedman_acc"] = A.friedman(m[MAIN])
    K["wilcoxon_acc"] = A.wilcoxon_vs(m, "PFCR", MAIN[1:])
    K["wilcoxon_ref"] = A.wilcoxon_vs(m, "PFCR", ["old:SVM@d=all", "DT-d3", "DT-d2", "old:PFC", "old:GK-conv"])
    K["wilcoxon_old"] = A.wilcoxon_vs(m, "old:PFC", ["old:GK-conv", "SVM", "SFC", "KNN", "Chi", "DT"])
    K["wilcoxon_noft_old"] = A.wilcoxon_vs(m, "PFCR-noft", ["old:PFC"])
    mr0, _ = A.mean_table(R, ["PFCR-rho0", "PFCR-nomerge"], "acc", "refit")
    K["refit_rho0"] = dict(mean=float(mr0["PFCR-rho0"].mean()), change=float((mr0["PFCR-rho0"] - m["PFCR-rho0"]).mean()))
    # ---------- safeguard (Section 5.1) ----------
    nb = sum(sum(1 for c, _ in run["val"] if c[0] == "PFCR" and c[4] > 0 and c[5] == 1 and c[6] == 0)
             for res in R.values() for run in res["runs"])
    ns = sum(len(run.get("safeguarded_val", [])) for res in R.values() for run in res["runs"])
    K["safeguard"] = dict(fits_rho=nb, safeguarded=ns,
                          per_dataset={n: sum(len(run.get("safeguarded_val", [])) for run in res["runs"]) for n, res in R.items()},
                          test=int(sum(run["sel"]["PFCR"]["test"].get("safeguarded", False) for res in R.values() for run in res["runs"])),
                          refit=int(sum(run["sel"]["PFCR"]["refit"].get("safeguarded", False) for res in R.values() for run in res["runs"])),
                          sel_rho=float(np.mean([run["sel"]["PFCR"]["cfg"][4] > 0 and not run["sel"]["PFCR"]["test"].get("safeguarded", False)
                                                 for res in R.values() for run in res["runs"]])))
    rhos = sorted({c[4] for res in R.values() for run in res["runs"] for c, _ in run["val"] if c[0] == "PFCR" and c[4] > 0})
    K["safeguard_by_rho"] = {str(rh): dict(
        fits=sum(sum(1 for c, _ in run["val"] if c[0] == "PFCR" and c[4] == rh and c[5] == 1 and c[6] == 0)
                 for res in R.values() for run in res["runs"]),
        safeguarded=sum(sum(1 for c in run.get("safeguarded_val", []) if c[4] == rh)
                        for res in R.values() for run in res["runs"])) for rh in rhos}
    sel_cf = [run["sel"]["PFCR"] for res in R.values() for run in res["runs"]]
    K["sel_rho_dist"] = {str(rh): float(np.mean([s["cfg"][4] == rh and not s["test"].get("safeguarded", False) for s in sel_cf]))
                         for rh in rhos}
    K["sel_rho_dist"]["0 (or safeguarded)"] = float(np.mean([s["cfg"][4] == 0 or s["test"].get("safeguarded", False) for s in sel_cf]))
    K["collapse"] = dict(test=int(sum(run["sel"]["PFCR"]["test"]["n_cond"] == 0 for res in R.values() for run in res["runs"])),
                         refit=int(sum(run["sel"]["PFCR"]["refit"]["n_cond"] == 0 for res in R.values() for run in res["runs"])),
                         refit_rho=int(sum(run["sel"]["PFCR"]["refit"]["n_cond"] == 0 and run["sel"]["PFCR"]["cfg"][4] > 0
                                           for res in R.values() for run in res["runs"])),
                         refit_sets=sorted({n for n, res in R.items() for run in res["runs"]
                                            if run["sel"]["PFCR"]["refit"]["n_cond"] == 0}))
    gap = (m["SVM"] - m["PFCR"]).sort_values(ascending=False)
    K["largest_gaps_svm"] = {k: float(v) for k, v in gap.head(6).items()}
    K["pfcr_best_on"] = [d for d in m.index if m.loc[d, "PFCR"] >= m.loc[d, MAIN].max() - 1e-12]
    # ---------- ablation (Table 2) ----------
    nll, _ = A.mean_table(R, ABL, "nll")
    cond, _ = A.mean_table(R, ABL, "n_cond")
    fa = A.friedman(m[ABL])
    K["friedman_abl"] = fa
    wa = {w["other"]: w for w in A.wilcoxon_vs(m, "PFCR", ABL[1:])}
    wn = {w["other"]: w for w in A.wilcoxon_vs(nll, "PFCR", ABL[1:], higher_better=False)}
    wc = {w["other"]: w for w in A.wilcoxon_vs(cond, "PFCR", ABL[1:], higher_better=False)}
    K["wilcoxon_abl"] = list(wa.values())
    K["wilcoxon_abl_nll"] = list(wn.values())
    K["wilcoxon_abl_cond"] = list(wc.values())
    K["abl_means"] = {v: dict(acc=float(m[v].mean()), nll=float(nll[v].mean()), cond=float(cond[v].mean()),
                              rank=float(fa["ranks"][v])) for v in ABL}
    tab = {}
    for v in ABL:
        w = wa.get(v)
        wl = "--" if w is None else f"{w['wins']}/{w['ties']}/{w['losses']}"
        pp = "--" if w is None else f"{w['p_holm']:.2g}" if w["p_holm"] < 0.01 else ("--" if w is None else f"{w['p_holm']:.2f}")
        tab[v] = [f"{m[v].mean():.3f}", f"{fa['ranks'][v]:.2f}", f"{nll[v].mean():.3f}", f"{cond[v].mean():.1f}", wl, pp]
    bold_best(tab, ABL, 0, {v: round(m[v].mean(), 3) for v in ABL}, True)
    bold_best(tab, ABL, 1, {v: round(fa["ranks"][v], 2) for v in ABL}, False)
    bold_best(tab, ABL, 2, {v: round(nll[v].mean(), 3) for v in ABL}, False)
    bold_best(tab, ABL, 3, {v: round(cond[v].mean(), 1) for v in ABL}, False)
    res_table(tab, os.path.join(out, "tab_ablation.tex"),
              f"Ablation over the 30 data sets: mean test accuracy, average rank among nine variants (the eight shown and "
              f"the two-phase GKFP design of Table~\\ref{{tab:calib}}; Friedman $p={tex_p(fa['p'])}$), mean log-loss, mean "
              f"number of conditions, and wins/ties/losses in accuracy and Holm-adjusted Wilcoxon $p$ of PFC-R against each "
              f"variant. Best value per column in bold.",
              "tab:ablation", ABL, ABL_LAB, ["Acc.", "Rank", "Log-loss", "Cond.", "W/T/L", "$p_{\\mathrm{Holm}}$"],
              commented=("old:PFC",))
    # ---------- probability estimates and size (Table 3) ----------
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
              "among the ten models in parentheses (lower Brier and log-loss); best value per column in "
              "bold. Rules: rules or leaves (summed over the trees for FIGS); Cond.: conditions.", "tab:calib", CM, CM_LAB,
              ["Brier", "Log-loss", "ECE", "Acc.", "Rules", "Cond."])
    K["complexity"] = comp
    for v in ["PFCR"] + [f"PFCR@Gc={k}" for k in (1, 2, 3)] + ["PFCR-noft", "PFCR-nomerge", "PFCR-rho0"]:
        mt = {met: A.mean_table(R, [v], met)[0][v] for met in ("acc", "nll", "n_rules", "n_cond")}
        K.setdefault("size", {})[v] = {met: float(np.nanmean(x)) for met, x in mt.items()}
    K["n_sets"] = float(np.nanmean(A.mean_table(R, ["PFCR"], "n_sets")[0]["PFCR"]))
    # ---------- selections ----------
    cf = [run["sel"]["PFCR"]["cfg"] for res in R.values() for run in res["runs"]]
    K["sel_pfcr"] = dict(d=float(np.mean([c[1] for c in cf])), Gc={k: float(np.mean([c[2] == k for c in cf])) for k in (1, 2, 3)},
                         lam0=float(np.mean([c[3] == 0 for c in cf])), rho=float(np.mean([c[4] > 0 for c in cf])),
                         mrmr=float(np.mean([c[7] == "mrmr" for c in cf])))
    K["sel_mrmr"] = {v: float(np.mean([run["sel"][v]["cfg"][-1] == "mrmr" for res in R.values() for run in res["runs"]]))
                     for v in ("SFC", "Chi", "KNN", "SVM", "DT")}
    K["sel_d"] = {v: float(np.mean([run["sel"][v]["cfg"][1] for res in R.values() for run in res["runs"]])) for v in MAIN}
    K["val_minus_test"] = {v: float(np.mean([run["sel"][v]["val_acc"] - run["sel"][v]["test"]["acc"]
                                             for res in R.values() for run in res["runs"]])) for v in MAIN}
    # ---------- accuracy against the number of attributes ----------
    K["trade_d"] = {}
    for meth in MAIN:
        K["trade_d"][meth] = {}
        for dd in (2, 3, 4, 5):
            mm, _ = A.mean_table(R, [f"{meth}@d={dd}"], "acc")
            K["trade_d"][meth][str(dd)] = dict(mean=float(mm.iloc[:, 0].mean()), median=float(mm.iloc[:, 0].median()))
    # ---------- refitting on training + validation data (supplementary Table S5) ----------
    mr, _ = A.mean_table(R, MAIN + ["old:PFC"], "acc", "refit")
    K["refit"] = dict(mean={c: float(mr[c].mean()) for c in MAIN + ["old:PFC"]}, friedman=A.friedman(mr[MAIN]),
                      wilcoxon=A.wilcoxon_vs(mr, "PFCR", MAIN[1:] + ["old:PFC"]),
                      change={c: float((mr[c] - m[c]).mean()) for c in MAIN + ["old:PFC"]})
    m.to_csv(os.path.join(out, "acc_mean.csv"))
    # ---------- FIGS ----------
    runs = [run for res in R.values() for run in res["runs"]]
    per = lambda v, key: [np.mean([run["sel"][v]["test"][key] for run in res["runs"]]) for res in R.values()]
    K["figs"] = dict(
        splits=float(np.mean(per("FIGS", "n_splits"))), trees=float(np.mean(per("FIGS", "n_trees"))),
        mrmr=float(np.mean([run["sel"]["FIGS"]["cfg"][-1] == "mrmr" for run in runs])),
        max_rules={str(k): float(np.mean([run["sel"]["FIGS"]["cfg"][2] == k for run in runs])) for k in (5, 10, 20)},
        softmax={met: float(np.mean([np.mean([run["sel"]["FIGS"]["test"]["softmax"][met] for run in res["runs"]])
                                     for res in R.values()])) for met in ("brier", "nll", "ece")})
    mf, _ = A.mean_table(R, ["PFCR", "FIGS", "FIGS@d=all", "FIGS-fisher"], "acc")
    K["figs"]["all_attr"] = float(mf["FIGS@d=all"].mean())
    K["figs"]["fisher_only"] = float(mf["FIGS-fisher"].mean())
    K["figs"]["wilcoxon_pfcr_vs_figs_all"] = A.wilcoxon_vs(mf, "PFCR", ["FIGS@d=all"])
    json.dump(K, open(os.path.join(out, "key_numbers.json"), "w"), indent=1, default=float)
    return K


if __name__ == "__main__":
    main(*sys.argv[1:])
