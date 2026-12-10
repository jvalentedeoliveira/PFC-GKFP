"""Membership-function coverage and overlap of GK and GKFP clusters (Sec. 5.2 of the paper).

Same setting as interpret_cv.stability: fitting set of the first split, d=3 Fisher-selected attributes,
G=2C, five random initial partitions shared by all lambdas. Membership functions: Gaussian, centre = prototype,
variance = diagonal of the data block of F_j. Measures as in interpret.semantic.

python stability_mf.py OUT_CSV
"""
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import data
import protocol as Pr
import run_experiment as E
from gkfp import gkfp, init_partition
from interpret import semantic

warnings.filterwarnings("ignore")


def main(out):
    rows = []
    for name in data.REGISTRY:
        di = E.NAMES.index(name)
        X, y, _, _ = data.load(name)
        C = int(y.max()) + 1
        tr, va, te = Pr.stratified_split(y, 1000 * di)
        fit = np.concatenate([tr, va])
        dd = min(3, X.shape[1])
        Xf, _, _, _ = E.prep(X, y, fit, te, dd)
        G = 2 * C
        for tag, lm in [("GK", 0.0), ("GKFP(0.05)", 0.05), ("GKFP(0.25)", 0.25), ("GKFP(1.0)", 1.0)]:
            cs, ss = [], []
            for s in range(5):
                cl = gkfp(Xf, G, zeta=E.zeta_of(lm, len(fit), G), U0=init_partition(len(fit), G, 977 * di + s))
                var = np.stack([np.diag(F[:dd, :dd]) for F in cl["F"]])
                c, sm, _ = semantic(cl["V"], var, Xf)
                cs.append(c)
                ss.append(sm)
            rows.append(dict(dataset=name, method=tag, coverage=np.mean(cs), sim=np.mean(ss)))
    mf = pd.DataFrame(rows)
    mf.to_csv(out, index=False)
    P = mf.pivot(index="dataset", columns="method")
    print(mf.groupby("method")[["coverage", "sim"]].mean().round(3))
    for lm in ["GKFP(0.05)", "GKFP(0.25)", "GKFP(1.0)"]:
        for m in ("coverage", "sim"):
            a, b = P[(m, lm)], P[(m, "GK")]
            print(lm, m, "diff %.3f" % (a - b).mean(), "higher on %d/%d" % ((a > b).sum(), len(a)),
                  "p=%.2g" % wilcoxon(a, b, zero_method="zsplit").pvalue)


if __name__ == "__main__":
    main(sys.argv[1])
