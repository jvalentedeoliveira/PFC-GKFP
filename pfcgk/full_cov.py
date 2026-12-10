"""Full-covariance antecedents: extra variants selected from the stored CV scores of run_cv.py.

Every configuration with full covariance was already scored by 5-fold CV in run_cv.py (same splits, folds, inputs
and initial partitions as all other methods). This script selects, by CV accuracy (ties: first in grid order),
the variants that run_cv.py did not define, refits each selected configuration on the whole fitting set with the
same seeds and tests it once:
  GK-full-IR    GK (lambda = 0), full covariance, ideal-region consequents
  GK-full-conv  GK (lambda = 0), full covariance, conventional consequents
  PFC-any       GKFP (lambda > 0), ideal regions, covariance type (diagonal or full) chosen by CV
  PFC-full@d=k  GKFP, ideal regions, full covariance, fixed number k of attributes (k = 2, 3, 5)

python full_cov.py RESULTS_CV_DIR OUT_DIR
"""
import os
import sys
import pickle
import warnings
from multiprocessing import Pool
import numpy as np
import data
import protocol as Pr
import run_experiment as E

warnings.filterwarnings("ignore")


def new_variants(D):
    small = lambda c: c[1] <= 5 or c[1] == D and D <= 5
    IRset = lambda c: not (c[5] == "ci" and c[6] == 1.0)
    conv = lambda c: c[5] == "ci" and c[6] == 1.0
    V = {"GK-full-IR": lambda c: c[0] == "PFC" and small(c) and c[3] == 0 and c[4] == "full" and IRset(c),
         "GK-full-conv": lambda c: c[0] == "PFC" and small(c) and c[3] == 0 and c[4] == "full" and conv(c),
         "PFC-any": lambda c: c[0] == "PFC" and small(c) and c[3] > 0 and IRset(c)}
    for k in (2, 3, 5):
        dv = min(k, D)
        V[f"PFC-full@d={k}"] = (lambda dv: lambda c: c[0] == "PFC" and c[1] == dv and c[3] > 0 and c[4] == "full" and IRset(c))(dv)
        V[f"PFC@d={k}"] = (lambda dv: lambda c: c[0] == "PFC" and c[1] == dv and c[3] > 0 and c[4] == "diag" and IRset(c))(dv)
    return V


def run_dataset(args):
    name, resdir, outdir = args
    path = os.path.join(outdir, name + ".pkl")
    if os.path.exists(path):
        return name
    R = pickle.load(open(os.path.join(resdir, name + ".pkl"), "rb"))
    di = E.NAMES.index(name)
    X, y, _, _ = data.load(name)
    C = int(y.max()) + 1
    V = new_variants(X.shape[1])
    out = []
    for run in R["runs"]:
        r = run["run"]
        tr, va, te = Pr.stratified_split(y, 1000 * di + r)
        fit = np.sort(np.concatenate([tr, va]))
        cache = {s["cfg"]: s["test"] for s in run["sel"].values()}
        sel = {}
        for vname, pred in V.items():
            cand = [(c, a) for c, a in run["cv"] if pred(c)]
            if not cand:
                continue
            best = max(range(len(cand)), key=lambda i: (cand[i][1], -i))
            cfg, cva = cand[best]
            if cfg not in cache:
                cache[cfg] = E.evaluate(di, X, y, C, fit, te, r, cfg, 1)
            sel[vname] = dict(cfg=cfg, cv_acc=cva, test=cache[cfg])
        out.append(dict(run=r, sel=sel))
    with open(path + ".tmp", "wb") as f:
        pickle.dump(dict(name=name, runs=out), f)
    os.replace(path + ".tmp", path)
    return name


def main(resdir, outdir, nproc=2):
    os.makedirs(outdir, exist_ok=True)
    names = [n for n in E.NAMES if os.path.exists(os.path.join(resdir, n + ".pkl"))]
    with Pool(nproc) as p:
        for nm in p.imap_unordered(run_dataset, [(n, resdir, outdir) for n in names]):
            print("FINISHED", nm, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
