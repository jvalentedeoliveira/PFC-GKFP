"""Hold-out tuning with the refined grids (main protocol of the revised manuscript).

For each of 10 stratified splits into training (50%), validation (25%) and test (25%) sets, every configuration of
every method (grids of run_cv.py) is fitted on the training set and scored by its validation accuracy; for each
variant the configuration with the best validation accuracy (ties: first in grid order) is selected. It is tested
(i) as fitted on the training set, i.e. exactly the model that was validated (main results), and (ii) after refitting
on training + validation data (sensitivity analysis). Inputs, Fisher selection, standardization and initial
partitions are shared by all methods.

python run_holdout2.py OUT_DIR [data sets]
"""
import os
import sys
import time
import pickle
import warnings
from multiprocessing import Pool
import numpy as np
import data
import protocol as Pr
import run_experiment as E
import run_cv as CV

warnings.filterwarnings("ignore")
NAMES = E.NAMES
# final grids of the CV round, including the second widening pass of extend_cv.py
CV.KS = tuple(CV.KS) + (45, 61)
CV.CHI_L = tuple(CV.CHI_L) + (9, 11)


def run_dataset(name):
    di = NAMES.index(name)
    X, y, names, n_full = data.load(name)
    C = int(y.max()) + 1
    D = X.shape[1]
    V = CV.variants(D, C)
    out = []
    t0 = time.time()
    for r in range(CV.N_RUNS):
        tr, va, te = Pr.stratified_split(y, 1000 * di + r)
        scores = CV.scores_one_split(di, X, y, C, tr, va, (r, 0), D)
        rows = list(scores.items())
        cache, sel = {}, {}
        for vname, pred in V.items():
            cand = [(c, a) for c, a in rows if pred(c)]
            if not cand:
                continue
            best = max(range(len(cand)), key=lambda i: (cand[i][1], -i))
            cfg, vacc = cand[best]
            if cfg not in cache:
                cache[cfg] = (E.evaluate(di, X, y, C, tr, te, r, cfg, 0),
                              E.evaluate(di, X, y, C, np.sort(np.concatenate([tr, va])), te, r, cfg, 1))
            sel[vname] = dict(cfg=cfg, val_acc=vacc, cv_acc=vacc, test=cache[cfg][0], refit=cache[cfg][1])
        out.append(dict(run=r, sel=sel, val=rows, n=(len(tr), len(va), len(te))))
        print(f"[{name}] run {r} ({time.time() - t0:.0f}s) PFC={sel['PFC']['test']['acc']:.3f} "
              f"SVM={sel['SVM']['test']['acc']:.3f}", flush=True)
    return dict(name=name, D=D, C=C, N=len(y), N_full=n_full, runs=out, names=names, protocol="hold-out")


def worker(args):
    name, outdir = args
    path = os.path.join(outdir, name + ".pkl")
    if not os.path.exists(path):
        res = run_dataset(name)
        with open(path + ".tmp", "wb") as f:
            pickle.dump(res, f)
        os.replace(path + ".tmp", path)
    return name


def main(outdir, names=None, nproc=2):
    os.makedirs(outdir, exist_ok=True)
    names = names or NAMES
    cost = {}
    for n in names:
        Xn, yn, _, _ = data.load(n)
        cost[n] = len(yn) * (yn.max() + 1) * (1 + Xn.shape[1] / 10)
    names = sorted(names, key=lambda n: -cost[n])
    with Pool(nproc) as p:
        for nm in p.imap_unordered(worker, [(n, outdir) for n in names]):
            print("FINISHED", nm, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or None)
