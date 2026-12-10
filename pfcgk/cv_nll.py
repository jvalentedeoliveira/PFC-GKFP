"""PFC (all ablation variants) and SFC tuned by cross-validated log-loss.

Same splits, folds, inputs, grids and initial partitions as run_cv.py (d <= 5 only); every configuration is
scored by its mean log-loss over the 5 folds, the best one (ties: first in grid order) is refitted on the whole
fitting set with the same seeds as in run_cv.py and tested once.

python cv_nll.py OUT_DIR [data sets]
"""
import os
import sys
import time
import pickle
import warnings
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
import data
import protocol as Pr
import run_experiment as E
import run_cv as CV
from gkfp import gkfp, init_partition, PFC
from models import SFC

warnings.filterwarnings("ignore")
NAMES = E.NAMES


def nll(y, p):
    s = p.sum(1, keepdims=True)
    p = np.where(s > 0, p / np.where(s > 0, s, 1), 1.0 / p.shape[1])
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-6, 1))))


def scores_one_split(di, X, y, C, tr, va, seed_phase, D):
    rows = {}
    ntr = len(tr)
    for d in E.d_grid(D):
        if d == D and D > 5:
            continue
        Xtr, Xva, _, _ = E.prep(X, y, tr, va, d)
        ytr, yva = y[tr], y[va]
        for gm in CV.G_MULT:
            G = gm * C
            if G > ntr // 2:
                continue
            seed = E.useed(di, seed_phase[0], G, seed_phase[1])
            U0 = init_partition(ntr, G, seed)
            for lam in (0.0,) + CV.LAMBDAS:
                try:
                    cl = gkfp(Xtr, G, zeta=E.zeta_of(lam, ntr, G), U0=U0)
                except Exception:
                    continue
                for cov in ("diag", "full"):
                    base = PFC(G, cov=cov, clustering=cl).fit_antecedents(Xtr)
                    la_va = base.log_activation(Xva)
                    for ir, par in CV.IRS:
                        base.ideal, base.par = ir, par
                        base.fit_consequents(Xtr, ytr, C)
                        p = base.predict_proba(None, la_va)
                        rows[("PFC", d, G, lam, cov, ir, par, 0)] = (nll(yva, p), float(np.mean(np.argmax(p, 1) == yva)))
            try:
                m = SFC(G, seed=seed).fit(Xtr, ytr, C)
                p = m.predict_proba(Xva)
                rows[("SFC", d, G)] = (nll(yva, p), float(np.mean(np.argmax(p, 1) == yva)))
            except Exception:
                pass
    return rows


def run_dataset(name):
    di = NAMES.index(name)
    X, y, _, _ = data.load(name)
    C = int(y.max()) + 1
    D = X.shape[1]
    V = {k: v for k, v in CV.variants(D, C).items()
         if not k.endswith("d=all") and k not in ("Chi", "KNN", "SVM", "DT", "DT-d2", "DT-d3")
         and not k.startswith(("Chi", "KNN", "SVM", "DT"))}
    out = []
    t0 = time.time()
    for r in range(CV.N_RUNS):
        tr, va, te = Pr.stratified_split(y, 1000 * di + r)
        fit = np.sort(np.concatenate([tr, va]))
        fold = CV.stratified_folds(y[fit], CV.K_FOLDS, 7 * di + 101 * r + 5)
        sc, order = defaultdict(list), {}
        for k in range(CV.K_FOLDS):
            itr, iva = fit[fold != k], fit[fold == k]
            for cfg, v in scores_one_split(di, X, y, C, itr, iva, (r, 10 + k), D).items():
                order.setdefault(cfg, len(order))
                sc[cfg].append(v)
        cv = [(c, float(np.mean([a for a, _ in s])), float(np.mean([b for _, b in s])))
              for c, s in sorted(sc.items(), key=lambda kv: order[kv[0]]) if len(s) == CV.K_FOLDS]
        cache, sel = {}, {}
        for vname, pred in V.items():
            cand = [t for t in cv if pred(t[0])]
            if not cand:
                continue
            best = min(range(len(cand)), key=lambda i: (cand[i][1], i))
            cfg, cvn, cva = cand[best]
            if cfg not in cache:
                cache[cfg] = E.evaluate(di, X, y, C, fit, te, r, cfg, 1)
            sel[vname] = dict(cfg=cfg, cv_nll=cvn, cv_acc=cva, test=cache[cfg])
        out.append(dict(run=r, sel=sel))
        print(f"[{name}] run {r} ({time.time() - t0:.0f}s) PFC={sel['PFC']['test']['nll']:.3f} "
              f"SFC={sel['SFC']['test']['nll']:.3f}", flush=True)
    return dict(name=name, D=D, C=C, runs=out)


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
