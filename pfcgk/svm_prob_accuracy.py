"""Accuracy of the SVM's Platt-scaled probabilities for the configurations selected by each criterion (Section S5).

The paper scores the SVM's accuracy with the plain SVC and its probabilities with the Platt-scaled SVC of
run_experiment.evaluate (two models with the same C and gamma). Under selection by log-loss or Brier score the
selected configuration is the one whose Platt-scaled probabilities are best, and its plain SVC can be much less
accurate (for C = 0.01 it often predicts the majority class), so that model's own accuracy is the accuracy of the
argmax of its probabilities. This script refits the Platt-scaled SVC of each selected configuration (same inputs,
splits and seeds as run_select_criteria.py), checks that its test log-loss is the stored one, and records the
accuracy of its argmax next to the plain SVC's.

OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=1 python svm_prob_accuracy.py SEL_DIR [data sets]
writes SEL_DIR/svm_prob_accuracy.json: {data set: {criterion: [[plain acc, argmax acc, |nll - stored nll|], ...]}}
"""
import os
import sys
import json
import pickle
import warnings
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC
import data
import protocol as Pr
import run_experiment as E
import select_criteria as S

warnings.filterwarnings("ignore")


def run(sel_dir, names=None):
    path = os.path.join(sel_dir, "svm_prob_accuracy.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    for name in (names or E.NAMES):
        p = os.path.join(sel_dir, name + ".pkl")
        if name in out or not os.path.exists(p):
            continue
        res = pickle.load(open(p, "rb"))
        sel = S.select(res)["SVM"]
        di = E.NAMES.index(name)
        X, y, _, _ = data.load(name)
        C = int(y.max()) + 1
        d_out = {}
        for c in S.CRITERIA:
            rows = []
            for r, s in enumerate(sel[c]):
                cfg = s["cfg"]
                d, Cs, g = cfg[1], cfg[2], cfg[3]
                E.SELECTOR = "mrmr" if cfg[-1] == "mrmr" else "fisher"
                tr, va, te = Pr.stratified_split(y, 1000 * di + r)
                Xtr, Xvt, _, _ = E.prep(X, y, tr, np.concatenate([va, te]), d)
                E.SELECTOR = "fisher"
                Xte = Xvt[len(va):]
                ytr, yte = y[tr], y[te]
                ncv = min(5, int(np.bincount(ytr)[np.unique(ytr)].min()))
                if ncv >= 2:
                    cal = CalibratedClassifierCV(SVC(C=Cs, gamma=g / d, kernel="rbf", random_state=r),
                                                 method="sigmoid", cv=ncv, ensemble=False).fit(Xtr, ytr)
                    pt = np.zeros((len(te), C))
                    pt[:, cal.classes_] = cal.predict_proba(Xte)
                    acc_p = float(np.mean(np.argmax(pt, 1) == yte))
                    nll = Pr.metrics(yte, pt, np.argmax(pt, 1), C)["nll"]
                    dn = abs(nll - s["test"]["nll"])
                else:                      # no calibration possible: probabilities are the plain SVC's one-hot votes
                    acc_p, dn = s["test"]["acc"], 0.0
                rows.append([float(s["test"]["acc"]), acc_p, float(dn)])
            d_out[c] = rows
        out[name] = d_out
        json.dump(out, open(path + ".tmp", "w"))
        os.replace(path + ".tmp", path)
        worst = max(x[2] for c in d_out for x in d_out[c])
        print(name, {c: (round(np.mean([x[0] for x in v]), 4), round(np.mean([x[1] for x in v]), 4)) for c, v in
                     d_out.items()}, "max |nll diff|", f"{worst:.1e}", flush=True)
    return out


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:] or None)
