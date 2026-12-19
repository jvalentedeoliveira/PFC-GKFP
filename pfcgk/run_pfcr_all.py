"""Ablation of PFC-R: initialization by GKFP on all the training data instead of within each class.

Everything else is as in run_pfcr.py (with the safeguard in pfcr.py): same splits and seeds, same inputs (Fisher or
mRMR, d <= 5), same grid of G_c in {1, 2, 3} (G = G_c * C clusters), lambda in {0, 0.1}, rho in {0.02, 0}, joint
fine-tuning, simplification, selection on the validation set with the same tie rule, test as fitted (phase 0) and
refit on training + validation (phase 1). Initial consequents: membership-weighted class frequencies with the same
Dirichlet smoothing.

Configurations: ("PFCRA", d, Gc, lam, rho, 1, merge, selector)
Variants:       "PFCR-all" (merge = 1, the counterpart of PFC-R) and "PFCR-all-nomerge" (merge = 0).

python run_pfcr_all.py OUT_DIR [data sets]
"""
import os
import sys
import copy
import time
import pickle
import warnings
from multiprocessing import Pool
import numpy as np
import data
import protocol as Pr
import run_pfcr as RP
from pfcr import PFCR

warnings.filterwarnings("ignore")
E = RP.E


def fit_variants_all(Xtr, ytr, C, Gc, lam, rho, seed):
    m0 = PFCR(Gc=Gc, zeta_rel=lam, rho=rho, finetune=True, merge=False, seed=seed, init="all").fit(Xtr, ytr, C)
    m1 = copy.deepcopy(m0).simplify(Xtr, np.eye(C)[ytr])
    return {0: m0, 1: m1}


def configs(D):
    small_d = [d for d in E.d_grid(D) if d <= 5 or (d == D and D <= 5)]
    return [("PFCRA", d, Gc, lam, rho, 1, sel) for sel in RP.SELECTORS for d in small_d for Gc in RP.GCS
            for lam in RP.LAMS for rho in RP.RHOS]


def decisiveness(m, X):
    """Mean over the training set of the posterior-weighted largest class probability of the rules."""
    th = np.exp(m.Q - m.Q.max(1, keepdims=True))
    th /= th.sum(1, keepdims=True)
    return float((m.rule_posteriors(X).mean(0) * th.max(1)).sum())


def score(di, X, y, C, tr, va, r):
    rows, cache = {}, {}
    for base in configs(X.shape[1]):
        _, d, Gc, lam, rho, ft, sel = base
        if (sel, d) not in cache:
            E.SELECTOR = sel
            cache[(sel, d)] = E.prep(X, y, tr, va, d)
            E.SELECTOR = "fisher"
        Xtr, Xva, _, _ = cache[(sel, d)]
        try:
            ms = fit_variants_all(Xtr, y[tr], C, Gc, lam, rho, RP.pfcr_seed(di, r, Gc, 0))
        except Exception:
            continue
        for mg, mdl in ms.items():
            rows[("PFCRA", d, Gc, lam, rho, ft, mg, sel)] = float(np.mean(mdl.predict(Xva) == y[va]))
    return rows


def evaluate(di, X, y, C, fit, te, r, cfg, phase):
    _, d, Gc, lam, rho, ft, mg, sel = cfg
    E.SELECTOR = sel
    Xf, Xte, feats, st = E.prep(X, y, fit, te, d)
    E.SELECTOR = "fisher"
    mdl = fit_variants_all(Xf, y[fit], C, Gc, lam, rho, RP.pfcr_seed(di, r, Gc, phase))[mg]
    proba = mdl.predict_proba(Xte)
    res = Pr.metrics(y[te], proba, np.argmax(proba, 1), C)
    nr, nc = mdl.complexity()
    res.update(n_rules=nr, n_cond=nc, feats=tuple(int(f) for f in feats), n_sets=float(np.mean(mdl.n_sets())),
               n_merged=int(mdl.n_merged), safeguarded=bool(mdl.safeguarded), decisive=decisiveness(mdl, Xf))
    return res


def run_dataset(name, outdir):
    di = RP.NAMES.index(name)
    X, y, _, _ = data.load(name)
    C = int(y.max()) + 1
    D = X.shape[1]
    small = lambda c: c[1] <= 5 or c[1] == D and D <= 5
    V = {"PFCR-all": lambda c: small(c) and c[6] == 1, "PFCR-all-nomerge": lambda c: small(c) and c[6] == 0}
    part = os.path.join(outdir, "partial", name + ".part.pkl")
    out = pickle.load(open(part, "rb")) if os.path.exists(part) else []
    t0 = time.time()
    for r in range(len(out), 10):
        tr, va, te = Pr.stratified_split(y, 1000 * di + r)
        fitrv = np.sort(np.concatenate([tr, va]))
        rows = list(score(di, X, y, C, tr, va, r).items())
        sel, cache = {}, {}
        for vname, pred in V.items():
            cand = [(c, a) for c, a in rows if pred(c)]
            if not cand:
                continue
            best = max(range(len(cand)), key=lambda i: (cand[i][1], -i))
            cfg, vacc = cand[best]
            if cfg not in cache:
                cache[cfg] = (evaluate(di, X, y, C, tr, te, r, cfg, 0), evaluate(di, X, y, C, fitrv, te, r, cfg, 1))
            sel[vname] = dict(cfg=cfg, val_acc=vacc, cv_acc=vacc, test=cache[cfg][0], refit=cache[cfg][1])
        out.append(dict(run=r, sel=sel, val=rows))
        with open(part + ".tmp", "wb") as f:
            pickle.dump(out, f)
        os.replace(part + ".tmp", part)
        print(f"[{name}] run {r} ({time.time() - t0:.0f}s) PFCR-all={sel['PFCR-all']['test']['acc']:.3f}", flush=True)
    return dict(name=name, D=D, C=C, N=len(y), runs=out, protocol="hold-out, PFC-R with all-data initialization")


def worker(args):
    name, outdir = args
    path = os.path.join(outdir, name + ".pkl")
    if not os.path.exists(path):
        res = run_dataset(name, outdir)
        with open(path + ".tmp", "wb") as f:
            pickle.dump(res, f)
        os.replace(path + ".tmp", path)
    return name


def main(outdir, names=None, nproc=2):
    os.makedirs(os.path.join(outdir, "partial"), exist_ok=True)
    names = names or RP.NAMES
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
