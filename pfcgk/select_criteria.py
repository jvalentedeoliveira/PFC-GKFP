"""Selection by validation accuracy, log-loss or Brier score from run_select_criteria.py output, and comparison with
the stored (accuracy-selected) results.

select(res) -> {variant: {criterion: [per-split dict(cfg, val, test)]}}
check(...)  -> how far the accuracy-selected models reproduce results/pfcr and results/figs

python select_criteria.py SEL_DIR PFCR_DIR FIGS_DIR [data sets]      (prints the check)
"""
import os
import sys
import pickle
import numpy as np
import run_experiment as E

CRITERIA = ("acc", "nll", "brier")
METHODS = ("PFCR", "SFC", "Chi", "KNN", "SVM", "DT", "DT-d3", "DT-d3L", "FIGS")


def _pred(meth):
    if meth == "DT-d3" or meth == "DT-d3L":
        return lambda c: c[0] == "DT" and c[2] is not None and c[2] <= 3
    return lambda c: c[0] == meth


def _vals(meth, row):
    cfg, val, test = row
    if meth == "DT-d3L":
        t = dict(test["laplace"]); t.update(n_rules=test["n_rules"], n_cond=test["n_cond"])
        return cfg, val["laplace"], t
    return cfg, val, {k: v for k, v in test.items() if k != "laplace"}


def select_split(rows, meth, crit):
    """First configuration in grid order with the best validation value (largest accuracy, smallest loss)."""
    cand = [_vals(meth, r) for r in rows if _pred(meth)(r[0])]
    if not cand:
        return None
    if crit == "acc":
        i = max(range(len(cand)), key=lambda i: (cand[i][1]["acc"], -i))
    else:
        i = min(range(len(cand)), key=lambda i: (cand[i][1][crit], i))
    cfg, val, test = cand[i]
    return dict(cfg=cfg, val=val, test=test)


def select(res):
    return {m: {c: [select_split(run["rows"], m, c) for run in res["runs"]] for c in CRITERIA} for m in METHODS}


def check(sel_dir, pfcr_dir, figs_dir, names=None):
    out = {}
    for name in (names or E.NAMES):
        p = os.path.join(sel_dir, name + ".pkl")
        if not os.path.exists(p):
            continue
        S = select(pickle.load(open(p, "rb")))
        P = pickle.load(open(os.path.join(pfcr_dir, name + ".pkl"), "rb"))
        F = pickle.load(open(os.path.join(figs_dir, name + ".pkl"), "rb"))
        d = {}
        for m in METHODS:
            same_cfg = same_test = 0
            for r, s in enumerate(S[m]["acc"]):
                if m == "FIGS":
                    st = F["runs"][r]["sel"]["FIGS"]
                    ref = st["test"]
                elif m == "DT-d3L":
                    st = P["runs"][r]["sel"]["DT-d3"]
                    ref = st["test"]["laplace"]
                else:
                    st = P["runs"][r]["sel"][m]
                    ref = st["test"]
                same_cfg += tuple(s["cfg"]) == tuple(st["cfg"])
                same_test += all(abs(s["test"][k] - ref[k]) < 1e-9 for k in ("acc", "nll", "brier", "ece"))
            d[m] = (same_cfg, same_test, len(S[m]["acc"]))
        out[name] = d
    return out


if __name__ == "__main__":
    res = check(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:] or None)
    for name, d in res.items():
        print(name, "  ".join(f"{m}: cfg {a}/{n}, test {b}/{n}" for m, (a, b, n) in d.items()))
