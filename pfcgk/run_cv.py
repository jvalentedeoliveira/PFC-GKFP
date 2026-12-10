"""Main experiment with 5-fold cross-validation tuning.

Per data set and run r (same 10 stratified 50/25/25 splits as before):
  * the fitting set is training + validation (75%); the test set (25%) is untouched;
  * every configuration of every method is scored by its mean accuracy over a stratified
    5-fold CV of the fitting set (all methods use the same folds; GK, GKFP and SFC use the
    same random initial partition for a given fold and number of rules);
  * the configuration with the best mean CV accuracy is selected (ties -> first in grid order,
    i.e. fewer attributes and fewer rules first), refitted on the whole fitting set and tested once.

Usage: python run_cv.py OUTDIR [dataset ...]
"""
import os, sys, time, pickle, warnings
import numpy as np
from collections import defaultdict
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, protocol as Pr
from gkfp import PFC, gkfp, gkfp_ms, init_partition
from models import SkWrap, SFC, ChiFRBCS
import run_experiment as E           # prep, useed, zeta_of, evaluate, make_model

warnings.filterwarnings("ignore")
N_RUNS = int(os.environ.get("N_RUNS", 10))
K_FOLDS = 5
LAMBDAS = (0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0)        # zeta = lambda * n_fit / G
LAMBDAS_ALL = (0.02, 0.1, 0.5)                          # coarser grid when d = D > 5 (reference only)
G_MULT = (1, 2, 3, 4)
G_MULT_ALL = (1, 2)
ALPHAS = (0.05, 0.1, 0.3, 0.5, 0.7, 0.9)
PCIS = (1.5, 2.0, 3.0, 4.0, 6.0)
IRS = [("ci", 1.0)] + [("alpha", a) for a in ALPHAS] + [("ci", p) for p in PCIS]
KS = (1, 3, 5, 7, 9, 11, 15, 21, 31)
SVM_C = (0.01, 0.1, 1, 10, 100, 1000)
SVM_G = (0.01, 0.1, 1, 10, 100)
DT_DEPTH = (1, 2, 3, 4, 6, 8, None)
DT_LEAF = (1, 5, 10)
DT_CCP = (0.0, 0.002, 0.01)
CHI_L = (3, 5, 7)
NAMES = E.NAMES



def stratified_folds(y, k, seed):
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        ic = rng.permutation(np.flatnonzero(y == c))
        fold[ic] = np.arange(len(ic)) % k
    return fold


def scores_one_split(di, X, y, C, tr, va, seed_phase, D):
    """Accuracy on `va` of every configuration fitted on `tr` (one CV fold)."""
    rows = {}
    ntr = len(tr)
    for d in E.d_grid(D):
        full_d = d == D and D > 5
        Xtr, Xva, _, _ = E.prep(X, y, tr, va, d)
        ytr, yva = y[tr], y[va]
        for gm in (G_MULT_ALL if full_d else G_MULT):
            G = gm * C
            if G > ntr // 2:
                continue
            seed = E.useed(di, seed_phase[0], G, seed_phase[1])
            for lam in (0.0,) + (LAMBDAS_ALL if full_d else LAMBDAS):
                try:
                    cl = gkfp_ms(Xtr, G, zeta=E.zeta_of(lam, ntr, G), seed=seed)   # gkfp.N_START starts
                except Exception:
                    continue
                for cov in (("diag",) if full_d else ("diag", "full")):
                    base = PFC(G, cov=cov, clustering=cl).fit_antecedents(Xtr)
                    la_va = base.log_activation(Xva)
                    for ir, par in IRS:
                        base.ideal, base.par = ir, par
                        base.fit_consequents(Xtr, ytr, C)
                        pred = np.argmax(base.predict_proba(None, la_va), axis=1)
                        rows[("PFC", d, G, lam, cov, ir, par, 0)] = float(np.mean(pred == yva))
            try:
                m = SFC(G, seed=seed).fit(Xtr, ytr, C)
                rows[("SFC", d, G)] = float(np.mean(m.predict(Xva) == yva))
            except Exception:
                pass
        for L in CHI_L:
            m = ChiFRBCS(L).fit(Xtr, ytr, C)
            rows[("Chi", d, L)] = float(np.mean(m.predict(Xva) == yva))
        for k in KS:
            if k <= ntr:
                m = SkWrap("KNN", k=k).fit(Xtr, ytr, C)
                rows[("KNN", d, k)] = float(np.mean(m.predict(Xva) == yva))
        for c in SVM_C:
            for g in SVM_G:
                m = SkWrap("SVM", C=c, gamma=g, seed=0).fit(Xtr, ytr, C)
                rows[("SVM", d, c, g)] = float(np.mean(m.predict(Xva) == yva))
        for dep in DT_DEPTH:
            for leaf in DT_LEAF:
                for ccp in DT_CCP:
                    m = SkWrap("DT", max_depth=dep, min_samples_leaf=leaf, ccp_alpha=ccp, seed=0).fit(Xtr, ytr, C)
                    rows[("DT", d, dep, leaf, ccp)] = float(np.mean(m.predict(Xva) == yva))
    return rows


def variants(D, C):
    V = E.variants(D, C)
    for k in [k for k in V if k.startswith("GKx5") or k.startswith("PFC@G=")]:
        del V[k]
    IRset = lambda c: not (c[5] == "ci" and c[6] == 1.0)
    small = lambda c: c[1] <= 5 or c[1] == D and D <= 5
    for k in G_MULT:
        V[f"PFC@G={k}C"] = (lambda k: lambda c: c[0] == "PFC" and small(c) and c[2] == k * C and c[3] > 0 and c[4] == "diag" and IRset(c))(k)
        V[f"SFC@G={k}C"] = (lambda k: lambda c: c[0] == "SFC" and small(c) and c[2] == k * C)(k)
    for dd in (4,):
        dv = min(dd, D)
        for meth in ("KNN", "SVM", "DT", "SFC", "Chi"):
            V[f"{meth}@d={dd}"] = (lambda meth, dv: lambda c: c[0] == meth and c[1] == dv)(meth, dv)
        V[f"PFC@d={dd}"] = (lambda dv: lambda c: c[0] == "PFC" and c[1] == dv and c[3] > 0 and c[4] == "diag" and IRset(c))(dv)
        V[f"GK-conv@d={dd}"] = (lambda dv: lambda c: c[0] == "PFC" and c[1] == dv and c[3] == 0 and c[4] == "diag" and c[5] == "ci" and c[6] == 1.0)(dv)
    return V


def evaluate(di, X, y, C, fit, te, r, cfg):
    """Refit cfg on the whole fitting set (phase 1 seeds) and test once."""
    if cfg[0] == "SVM":
        E.SVM_C = SVM_C
    return E.evaluate(di, X, y, C, fit, te, r, cfg, 1)


def run_dataset(name):
    di = NAMES.index(name)
    X, y, names, n_full = data.load(name)
    C = int(y.max()) + 1
    D = X.shape[1]
    V = variants(D, C)
    out = []
    t0 = time.time()
    for r in range(N_RUNS):
        tr, va, te = Pr.stratified_split(y, 1000 * di + r)
        fit = np.sort(np.concatenate([tr, va]))
        fold = stratified_folds(y[fit], K_FOLDS, 7 * di + 101 * r + 5)
        acc = defaultdict(list)
        order = {}
        for k in range(K_FOLDS):
            itr, iva = fit[fold != k], fit[fold == k]
            rows = scores_one_split(di, X, y, C, itr, iva, (r, 10 + k), D)
            for cfg, a in rows.items():
                order.setdefault(cfg, len(order))
                acc[cfg].append(a)
        cv = [(cfg, float(np.mean(a))) for cfg, a in sorted(acc.items(), key=lambda kv: order[kv[0]])
              if len(a) == K_FOLDS]
        cache, sel = {}, {}
        for vname, pred in V.items():
            cand = [(c, a) for c, a in cv if pred(c)]
            if not cand:
                continue
            best = max(range(len(cand)), key=lambda i: (cand[i][1], -i))
            cfg, cvacc = cand[best]
            if cfg not in cache:
                cache[cfg] = evaluate(di, X, y, C, fit, te, r, cfg)
            sel[vname] = dict(cfg=cfg, cv_acc=cvacc, test=cache[cfg])
        out.append(dict(run=r, sel=sel, cv=cv, n=(len(fit), len(te))))
        print(f"[{name}] run {r} done ({time.time() - t0:.0f}s) PFC={sel['PFC']['test']['acc']:.3f} "
              f"GK-conv={sel['GK-conv']['test']['acc']:.3f} SVM={sel['SVM']['test']['acc']:.3f}", flush=True)
    return dict(name=name, D=D, C=C, N=len(y), N_full=n_full, runs=out, names=names, protocol="5-fold CV")


def worker(args):
    name, outdir = args
    path = os.path.join(outdir, name + ".pkl")
    if os.path.exists(path):
        return name
    res = run_dataset(name)
    with open(path + ".tmp", "wb") as f:
        pickle.dump(res, f)
    os.replace(path + ".tmp", path)
    return name


if __name__ == "__main__":
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    todo = sys.argv[2:] or NAMES
    cost = {}
    for n in todo:
        Xn, yn, _, _ = data.load(n)
        cost[n] = len(yn) * (yn.max() + 1) * (1 + Xn.shape[1] / 10)
    todo = sorted(todo, key=lambda n: -cost[n])
    with Pool(int(os.environ.get("NPROC", 2))) as p:
        for nm in p.imap_unordered(worker, [(n, outdir) for n in todo]):
            print("FINISHED", nm, flush=True)
