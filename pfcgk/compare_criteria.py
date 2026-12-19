"""Compare model selection by validation accuracy, log-loss and Brier score (supplementary Section S5).

Reads run_select_criteria.py output, selects every method by each criterion (select_criteria.select), and writes
OUT_DIR/criteria_numbers.json, OUT_DIR/criteria_by_dataset.csv (mean test metrics per data set, method and
criterion; for the SVM, acc is the plain SVC's under accuracy selection and the argmax of the Platt-scaled
probabilities under log-loss and Brier selection, and svm_plain_svc_acc is always the plain SVC's) and
OUT_DIR/tab_criteria_supp.tex. Statistics as in the paper (analyze.py): per data set, the mean over
the 10 splits; Friedman test with the Iman-Davenport correction; Wilcoxon signed-rank tests with Holm's correction.

python compare_criteria.py SEL_DIR PFCR_DIR FIGS_DIR OUT_DIR
"""
import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import analyze as A
import run_experiment as E
import select_criteria as S

MET = ("acc", "brier", "nll", "ece", "n_rules", "n_cond")
HB = dict(acc=True, brier=False, nll=False, ece=False, n_rules=False, n_cond=False)
SEVEN = ["PFCR", "SFC", "Chi", "KNN", "SVM", "DT", "FIGS"]
NINE = SEVEN + ["DT-d3", "DT-d3L"]
LABEL = {"PFCR": "PFC-R", "SFC": "SFC", "Chi": "Chi-FRBCS", "KNN": "KNN", "SVM": "SVM", "DT": "DT", "FIGS": "FIGS",
         "DT-d3": "DT (depth $\\le3$)", "DT-d3L": "DT (depth $\\le3$, Laplace)"}
CRIT = {"acc": "accuracy", "nll": "log-loss", "brier": "Brier score"}


def build(sel_dir):
    """Selected models per data set. For the SVM under log-loss and Brier selection, test accuracy is that of the
    argmax of its Platt-scaled probabilities (svm_prob_accuracy.py; the plain SVC's is kept as acc_plain); under
    accuracy selection it is the plain SVC's, as in the paper."""
    sp = os.path.join(sel_dir, "svm_prob_accuracy.json")
    SVMP = json.load(open(sp)) if os.path.exists(sp) else None
    R = {}
    for name in E.NAMES:
        if not os.path.exists(os.path.join(sel_dir, name + ".pkl")):
            continue
        res = pickle.load(open(os.path.join(sel_dir, name + ".pkl"), "rb"))
        sel = S.select(res)
        runs = []
        for i in range(len(res["runs"])):
            runs.append(dict(sel={f"{m}|{c}": dict(cfg=sel[m][c][i]["cfg"], test=sel[m][c][i]["test"])
                                  for m in S.METHODS for c in S.CRITERIA if sel[m][c][i] is not None}))
        if SVMP is not None:
            for c in ("nll", "brier"):
                for i, run in enumerate(runs):
                    t = dict(run["sel"][f"SVM|{c}"]["test"])
                    plain, prob, dn = SVMP[name][c][i]
                    assert abs(plain - t["acc"]) < 1e-12 and dn < 1e-6, (name, c, i)
                    t["acc_plain"], t["acc"] = plain, prob
                    run["sel"][f"SVM|{c}"]["test"] = t
            for i, run in enumerate(runs):
                t = dict(run["sel"]["SVM|acc"]["test"])
                t["acc_plain"], t["acc_prob"] = t["acc"], SVMP[name]["acc"][i][1]
                run["sel"]["SVM|acc"]["test"] = t
        R[name] = dict(runs=runs)
    return R


def table(R, variants, metric):
    t = A.mean_table(R, variants, metric)[0]
    return t.astype(float)


def main(sel_dir, pfcr_dir, figs_dir, out):
    os.makedirs(out, exist_ok=True)
    R = build(sel_dir)
    K = {"n_datasets": len(R), "check_accuracy_arm": S.check(sel_dir, pfcr_dir, figs_dir)}
    # means over the data sets
    K["mean"] = {m: {c: {k: float(np.nanmean(table(R, [f"{m}|{c}"], k).values)) for k in MET}
                     for c in S.CRITERIA} for m in NINE}
    if all(f"SVM|{c}" in R[n]["runs"][0]["sel"] and "acc_plain" in R[n]["runs"][0]["sel"][f"SVM|{c}"]["test"]
           for n in R for c in S.CRITERIA):
        K["svm_plain_acc"] = {c: float(np.nanmean(table(R, [f"SVM|{c}"], "acc_plain").values)) for c in S.CRITERIA}
        K["svm_prob_acc_under_acc_selection"] = float(np.nanmean(table(R, ["SVM|acc"], "acc_prob").values))
    # within method: log-loss (and Brier) selection against accuracy selection
    K["within"] = {}
    for m in NINE:
        K["within"][m] = {}
        for c in ("nll", "brier"):
            rows = []
            for k in ("acc", "brier", "nll", "ece", "n_cond"):
                if k == "n_cond" and m in ("KNN", "SVM"):
                    continue
                df = pd.concat([table(R, [f"{m}|{c}"], k), table(R, [f"{m}|acc"], k)], axis=1)
                w = A.wilcoxon_vs(df, f"{m}|{c}", [f"{m}|acc"], HB[k])[0]
                rows.append(dict(metric=k, raw_diff=float((df[f"{m}|{c}"] - df[f"{m}|acc"]).mean()),
                                 wins=w["wins"], ties=w["ties"], losses=w["losses"], p=w["p"]))
            K["within"][m][c] = rows
    # between methods, under each criterion
    K["between"] = {}
    for c in S.CRITERIA:
        K["between"][c] = {}
        for k, group in (("acc", SEVEN), ("brier", NINE), ("nll", NINE), ("ece", NINE)):
            t = table(R, [f"{m}|{c}" for m in group], k)
            t.columns = group
            fr = A.friedman(t, HB[k])
            wv = A.wilcoxon_vs(t, "PFCR", [m for m in group if m != "PFCR"], HB[k])
            K["between"][c][k] = dict(friedman=fr, wilcoxon=wv, mean={m: float(t[m].mean()) for m in group},
                                      lowest_or_highest=str(t.mean().idxmax() if HB[k] else t.mean().idxmin()))
    # per data set
    rows = []
    for m in NINE:
        for c in S.CRITERIA:
            for k in MET + (("acc_plain",) if m == "SVM" and "svm_plain_acc" in K else ()):
                s = table(R, [f"{m}|{c}"], k).iloc[:, 0]
                for name, v in s.items():
                    rows.append(dict(dataset=name, method=LABEL[m].replace("$\\le3$", "<=3"), criterion=CRIT[c],
                                     metric=k, mean=v))
    df = pd.DataFrame(rows).pivot_table(index=["dataset", "method", "criterion"], columns="metric", values="mean")
    df = df[[k for k in MET + ("acc_plain",) if k in df.columns]].reset_index()
    df = df.rename(columns={"acc_plain": "svm_plain_svc_acc"})
    df.to_csv(os.path.join(out, "criteria_by_dataset.csv"), index=False, float_format="%.4f")
    # supplementary table: means under each criterion, with average ranks among the nine models
    L = ["\\begin{longtable}{ll|cccc|cc}",
         "\\caption{Model selection by validation accuracy, log-loss or Brier score (Section S5): test accuracy, Brier "
         "score, log-loss and expected calibration error, means over the 30 data sets with average ranks among the "
         "nine models selected by the same criterion in parentheses (for accuracy, among the seven methods of the paper), and mean numbers of rules "
         "and conditions. Same splits, grids and inputs as the paper; each model selected and tested as in the paper, "
         "only the validation criterion differs. For the SVM selected by log-loss or Brier score, accuracy is that "
         "of the argmax of its Platt-scaled probabilities (Section S5).}\\\\",
         "\\hline", "Model & Selected by & Acc. & Brier & Log-loss & ECE & Rules & Cond.\\\\", "\\hline",
         "\\endfirsthead", "\\hline", "Model & Selected by & Acc. & Brier & Log-loss & ECE & Rules & Cond.\\\\",
         "\\hline", "\\endhead"]
    for m in NINE:
        for c in S.CRITERIA:
            cells = []
            for k in ("acc", "brier", "nll", "ece"):
                group = SEVEN if k == "acc" else NINE
                b = K["between"][c][k]
                v = K["mean"][m][c][k]
                rk = b["friedman"]["ranks"].get(m) if m in group else None
                cells.append(f"{v:.3f}" + (f" ({rk:.1f})" if rk is not None else ""))
            for k in ("n_rules", "n_cond"):
                v = K["mean"][m][c][k]
                cells.append("--" if not np.isfinite(v) else f"{v:.1f}")
            L.append(f"{LABEL[m] if c == 'acc' else ''} & {CRIT[c]} & " + " & ".join(cells) + " \\\\")
        L.append("\\hline")
    L.append("\\end{longtable}")
    open(os.path.join(out, "tab_criteria_supp.tex"), "w").write("\n".join(L) + "\n")
    json.dump(K, open(os.path.join(out, "criteria_numbers.json"), "w"), indent=1, default=float)
    return K


if __name__ == "__main__":
    K = main(*sys.argv[1:5])
    for name, d in K["check_accuracy_arm"].items():
        bad = {m: v for m, v in d.items() if v[0] < v[2] or v[1] < v[2]}
        print("check", name, "all identical" if not bad else bad)
    for m in NINE:
        print(m, " | ".join(f"{c}: acc {K['mean'][m][c]['acc']:.4f} brier {K['mean'][m][c]['brier']:.4f} "
                            f"nll {K['mean'][m][c]['nll']:.4f} ece {K['mean'][m][c]['ece']:.4f} "
                            f"cond {K['mean'][m][c]['n_cond']:.1f}" for c in S.CRITERIA))
