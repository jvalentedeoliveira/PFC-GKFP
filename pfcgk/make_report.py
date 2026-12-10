"""Build tables (LaTeX), figures and key numbers from the results.

python make_report.py RESULTS_DIR OUT_DIR
"""
import os, sys, json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A
import data
import figures as Fg
import matplotlib.pyplot as plt

MAIN = ["PFC", "SFC", "Chi", "KNN", "SVM", "DT"]
LABEL = {"PFC": "PFC (GKFP)", "SFC": "SFC", "Chi": "Chi-FRBCS", "KNN": "KNN", "SVM": "SVM", "DT": "DT",
         "GK-conv": "GK + conv.", "GK-IR": "GK + IR", "GKx5-conv": "GK$\\times$5 + conv.",
         "GKx5-IR": "GK$\\times$5 + IR", "GKFP-conv": "GKFP + conv.", "GKFP-alpha": "GKFP + $\\alpha$-cut",
         "GKFP-CI": "GKFP + CI", "PFC-full": "GKFP + IR, full cov.", "PFC-full-conv": "GKFP + conv., full cov.",
         "DT-d2": "DT (depth $\\le$ 2)", "DT-d3": "DT (depth $\\le$ 3)", "SVM@d=all": "SVM (all attr.)"}
ABL = ["PFC", "GKFP-conv", "GK-IR", "GK-conv", "GKx5-IR", "GKx5-conv", "GKFP-alpha", "GKFP-CI", "PFC-full"]
KEY = {}


def tex_main_table(m, s, out, caption, label, cols, ref_cols=()):
    order = list(data.REGISTRY.keys())
    m = m.loc[[d for d in order if d in m.index]]
    s = s.loc[m.index]
    lines = []
    allc = list(cols) + list(ref_cols)
    lines.append("\\begin{table*}[!t]\n\\centering\n\\scriptsize")
    lines.append(f"\\caption{{{caption}}}\n\\label{{{label}}}")
    lines.append("\\setlength{\\tabcolsep}{3.2pt}")
    lines.append("\\begin{tabular}{l" + "c" * len(cols) + ("|" + "c" * len(ref_cols) if ref_cols else "") + "}\n\\hline")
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
    lines.append("\\hline\n\\end{tabular}\n\\end{table*}")
    open(out, "w").write("\n".join(lines) + "\n")


def summary_rows(df, control, others, higher_better=True):
    fr = A.friedman(df[[control] + others], higher_better)
    wil = {r["other"]: r for r in A.wilcoxon_vs(df, control, others, higher_better)}
    return fr, wil


def main(resdir, outdir):
    os.makedirs(outdir, exist_ok=True)
    R = A.load_all(resdir)
    KEY["n_datasets"] = len(R)
    # ---------------- accuracy, main protocol -----------------
    allv = MAIN + ABL + ["PFC-full-conv", "DT-d2", "DT-d3", "SVM@d=all", "KNN@d=all", "DT@d=all"]
    allv = list(dict.fromkeys(allv))
    m, s = A.mean_table(R, allv, "acc")
    m.to_csv(os.path.join(outdir, "acc_mean.csv")); s.to_csv(os.path.join(outdir, "acc_sd.csv"))
    tex_main_table(m, s, os.path.join(outdir, "tab_main.tex"),
                   "Test accuracy, mean (standard deviation) over 10 runs. All methods select $d\\le 5$ attributes, "
                   "their hyperparameters and their model on the validation set. Best of the six compared methods in bold. "
                   "The last column (SVM, all attributes) is a reference and is not ranked.",
                   "tab:main", MAIN, ref_cols=["SVM@d=all"])
    fr = A.friedman(m[MAIN])
    KEY["friedman_acc"] = fr
    wil = A.wilcoxon_vs(m, "PFC", [c for c in MAIN if c != "PFC"])
    KEY["wilcoxon_acc"] = wil
    KEY["mean_acc"] = {c: float(m[c].mean()) for c in allv}
    # PFC vs SVM all attributes
    KEY["wilcoxon_acc_ref"] = A.wilcoxon_vs(m, "PFC", ["SVM@d=all", "KNN@d=all", "DT@d=all", "DT-d3", "DT-d2"])
    # ---------------- ablation -----------------
    fa = A.friedman(m[ABL])
    KEY["friedman_abl"] = fa
    KEY["wilcoxon_abl"] = A.wilcoxon_vs(m, "PFC", [c for c in ABL if c != "PFC"])
    pairs = [("GKFP-conv", "GK-conv"), ("PFC", "GK-IR"), ("PFC", "GKx5-IR"), ("GKFP-conv", "GKx5-conv"),
             ("GK-IR", "GK-conv"), ("PFC", "GKFP-conv"), ("GKx5-IR", "GKx5-conv"),
             ("GKFP-alpha", "GKFP-CI"), ("PFC", "PFC-full"), ("PFC-full", "PFC-full-conv")]
    pw = []
    for a, b in pairs:
        r = A.wilcoxon_vs(m, a, [b])[0]
        r["a"] = a
        pw.append(r)
    KEY["ablation_pairs"] = pw
    # ---------------- refit protocol (sensitivity) -----------------
    mr, sr = A.mean_table(R, MAIN + ["GK-conv", "GKFP-conv", "GK-IR"], "acc", "refit")
    mr.to_csv(os.path.join(outdir, "acc_refit_mean.csv"))
    KEY["friedman_refit"] = A.friedman(mr[MAIN])
    KEY["wilcoxon_refit"] = A.wilcoxon_vs(mr, "PFC", [c for c in MAIN if c != "PFC"])
    KEY["mean_acc_refit"] = {c: float(mr[c].mean()) for c in mr.columns}
    # ---------------- calibration -----------------
    cal = {}
    for met in ("brier", "nll", "ece"):
        mm, _ = A.mean_table(R, MAIN + ["GK-conv", "GKFP-conv", "PFC-full"], met)
        mm.to_csv(os.path.join(outdir, f"{met}_mean.csv"))
        cal[met] = dict(mean={c: float(mm[c].mean()) for c in mm.columns},
                        friedman=A.friedman(mm[MAIN], higher_better=False),
                        wilcoxon=A.wilcoxon_vs(mm, "PFC", [c for c in MAIN if c != "PFC"] + ["GKFP-conv", "GK-conv"], higher_better=False))
    KEY["calibration"] = cal
    # ---------------- complexity -----------------
    comp = {}
    for v in MAIN + ["GK-conv", "GKFP-conv", "DT-d2", "DT-d3", "PFC@G=1C", "PFC@G=2C", "PFC@G=3C"]:
        nr = A.per_run(R, v, "n_rules"); nc = A.per_run(R, v, "n_cond")
        if nr:
            comp[v] = dict(rules=float(np.nanmean([a.mean() for a in nr.values()])),
                           cond=float(np.nanmean([a.mean() for a in nc.values()])))
    KEY["complexity"] = comp
    # selected d per method, ideal-region type, lambda
    sel = {"d": {}, "ir": {}, "lam": {}, "G_over_C": {}}
    for v in MAIN + ["GK-conv"]:
        ds = [run["sel"][v]["cfg"][1] for res in R.values() for run in res["runs"]]
        sel["d"][v] = float(np.mean(ds))
    irs = [run["sel"]["PFC"]["cfg"][5] for res in R.values() for run in res["runs"]]
    sel["ir"] = {k: irs.count(k) / len(irs) for k in set(irs)}
    lams = [run["sel"]["PFC"]["cfg"][3] for res in R.values() for run in res["runs"]]
    sel["lam"] = {str(k): lams.count(k) / len(lams) for k in sorted(set(lams))}
    gs = [run["sel"]["PFC"]["cfg"][2] / res["C"] for res in R.values() for run in res["runs"]]
    sel["G_over_C"] = {str(k): gs.count(k) / len(gs) for k in sorted(set(gs))}
    KEY["selection"] = sel
    # validation optimism (val acc - test acc), PFC vs others
    opt = {}
    for v in MAIN:
        dif = [run["sel"][v]["val_acc"] - run["sel"][v]["test"]["acc"] for res in R.values() for run in res["runs"]]
        opt[v] = float(np.mean(dif))
    KEY["val_minus_test"] = opt
    # ---------------- trade-off: accuracy vs d -----------------
    trade = {}
    for meth in ["PFC", "SFC", "Chi", "KNN", "SVM", "DT"]:
        trade[meth] = {}
        for dd in (2, 3, 5, "all"):
            mm, _ = A.mean_table(R, [f"{meth}@d={dd}"], "acc")
            trade[meth][str(dd)] = float(mm.iloc[:, 0].mean())
    KEY["trade_d"] = trade
    with open(os.path.join(outdir, "key_numbers.json"), "w") as f:
        json.dump(KEY, f, indent=1, default=float)
    return R, m


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
