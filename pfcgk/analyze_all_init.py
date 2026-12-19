"""Class-wise (PFC-R) versus all-data (PFCR-all) GKFP initialization: paired comparison over the 30 data sets.

python analyze_all_init.py RESULTS_DIR DECISIVE_CSV OUT_DIR
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats
import analyze as A


def wil(a, b, higher_better=True):
    d = (a - b) if higher_better else (b - a)
    w, l = int((d > 1e-12).sum()), int((d < -1e-12).sum())
    p = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(a, b, zero_method="zsplit").pvalue)
    return dict(diff=float((a - b).mean()), wins=w, ties=len(d) - w - l, losses=l, p=p)


def main(resdir, dcsv, out):
    os.makedirs(out, exist_ok=True)
    R = A.load_all(resdir)
    V = ["PFCR", "PFCR-all", "PFCR-all-nomerge", "PFCR-nomerge"]
    K = {}
    T = {}
    for met in ("acc", "nll", "brier", "ece", "n_rules", "n_cond"):
        T[met] = A.mean_table(R, V, met)[0]
    for met in ("acc", "nll"):
        T[met + "_refit"] = A.mean_table(R, V, met, "refit")[0]
    C = pd.Series({n: res["C"] for n, res in R.items()})
    hb = {"acc": True, "acc_refit": True}
    K["means"] = {met: {v: float(t[v].mean()) for v in V} for met, t in T.items()}
    K["paired"] = {met: wil(t["PFCR"], t["PFCR-all"], hb.get(met, False)) for met, t in T.items()}
    K["merge_effect_all"] = {met: wil(T[met]["PFCR-all"], T[met]["PFCR-all-nomerge"], hb.get(met, False))
                             for met in ("acc", "nll", "n_cond")}
    grp = {"two-class": C.index[C == 2], "multi-class": C.index[C > 2]}
    K["by_group"] = {}
    for g, idx in grp.items():
        K["by_group"][g] = dict(n=len(idx), sets=sorted(idx),
                                **{met: dict(cls=float(T[met].loc[idx, "PFCR"].mean()), all=float(T[met].loc[idx, "PFCR-all"].mean()),
                                             **wil(T[met].loc[idx, "PFCR"], T[met].loc[idx, "PFCR-all"], hb.get(met, False)))
                                   for met in ("acc", "nll", "n_rules", "n_cond")})
    # per-data-set table
    D = pd.DataFrame({"C": C, "acc_cls": T["acc"]["PFCR"], "acc_all": T["acc"]["PFCR-all"],
                      "nll_cls": T["nll"]["PFCR"], "nll_all": T["nll"]["PFCR-all"],
                      "rules_cls": T["n_rules"]["PFCR"], "rules_all": T["n_rules"]["PFCR-all"],
                      "cond_cls": T["n_cond"]["PFCR"], "cond_all": T["n_cond"]["PFCR-all"]})
    D["d_acc"] = D.acc_all - D.acc_cls
    # per-run sign test on the 300 paired runs (descriptive)
    pr = {v: A.per_run(R, v, "acc") for v in ("PFCR", "PFCR-all")}
    dd = np.concatenate([np.asarray(pr["PFCR-all"][n]) - np.asarray(pr["PFCR"][n]) for n in R])
    K["runs"] = dict(n=len(dd), all_better=int((dd > 1e-12).sum()), equal=int((np.abs(dd) <= 1e-12).sum()),
                     cls_better=int((dd < -1e-12).sum()))
    # decisiveness
    dec_all = pd.Series({n: np.mean([run["sel"]["PFCR-all"]["test"]["decisive"] for run in res["runs"]]) for n, res in R.items()})
    if os.path.exists(dcsv):
        dc = pd.read_csv(dcsv)
        K["reproduction_mismatch"] = int((np.abs(dc.acc - dc.acc_stored) > 1e-12).sum())
        dec_cls = dc.groupby("name").decisive.mean()
        D["dec_cls"], D["dec_all"] = dec_cls, dec_all
        K["decisive"] = dict(cls=float(dec_cls.mean()), all=float(dec_all.mean()), **wil(dec_cls, dec_all))
        for g, idx in grp.items():
            K["decisive"][g] = dict(cls=float(dec_cls[idx].mean()), all=float(dec_all[idx].mean()))
        K["corr_ddec_dacc"] = float(stats.spearmanr(D.dec_all - D.dec_cls, D.d_acc).correlation)
    else:
        D["dec_all"] = dec_all
    # selections, safeguard, collapse
    for v in ("PFCR", "PFCR-all"):
        cf = [run["sel"][v]["cfg"] for res in R.values() for run in res["runs"]]
        K.setdefault("sel", {})[v] = dict(Gc={k: float(np.mean([c[2] == k for c in cf])) for k in (1, 2, 3)},
                                          d=float(np.mean([c[1] for c in cf])), lam0=float(np.mean([c[3] == 0 for c in cf])),
                                          rho=float(np.mean([c[4] > 0 for c in cf])),
                                          mrmr=float(np.mean([c[7] == "mrmr" for c in cf])))
        K.setdefault("safeguard_test", {})[v] = int(sum(run["sel"][v]["test"].get("safeguarded", False)
                                                        for res in R.values() for run in res["runs"]))
        K.setdefault("safeguard_refit", {})[v] = int(sum(run["sel"][v]["refit"].get("safeguarded", False)
                                                         for res in R.values() for run in res["runs"]))
        K.setdefault("collapsed_test", {})[v] = int(sum(run["sel"][v]["test"]["n_cond"] == 0
                                                        for res in R.values() for run in res["runs"]))
        K.setdefault("val_minus_test", {})[v] = float(np.mean([run["sel"][v]["val_acc"] - run["sel"][v]["test"]["acc"]
                                                               for res in R.values() for run in res["runs"]]))
    K["top_gains_all"] = {k: float(v) for k, v in D.d_acc.sort_values(ascending=False).head(6).items()}
    K["top_losses_all"] = {k: float(v) for k, v in D.d_acc.sort_values().head(6).items()}
    D.sort_values("d_acc").to_csv(os.path.join(out, "all_init_per_dataset.csv"), float_format="%.4f")
    json.dump(K, open(os.path.join(out, "all_init.json"), "w"), indent=1, default=float)
    return K, D


if __name__ == "__main__":
    K, D = main(*sys.argv[1:4])
    print(json.dumps(K, indent=1, default=float))
    print(D.sort_values("d_acc").round(3).to_string())
