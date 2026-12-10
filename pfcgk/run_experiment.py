"""Main experiment: every method, same splits, same pre-processing, same initial partitions.

Usage: python run_experiment.py OUTDIR [dataset ...]
Writes OUTDIR/<dataset>.pkl with, per run, the validation table and the test results of
every variant (a variant = a method + the subset of its configurations it may select from).
"""
import os, sys, time, pickle, warnings
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, protocol as Pr
from gkfp import PFC, gkfp, init_partition
from models import SkWrap, SFC, ChiFRBCS
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings("ignore")
N_RUNS = int(os.environ.get("N_RUNS", 10))
N_RESTART = 5                                     # GK restarts = number of GKFP zeta values
LAMBDAS = (0.05, 0.1, 0.25, 0.5, 1.0)            # zeta = lambda * n_fit / G
ALPHAS = (0.1, 0.3, 0.5, 0.7, 0.9)
PCIS = (1.5, 2.0, 3.0, 4.0)
IRS = [("ci", 1.0)] + [("alpha", a) for a in ALPHAS] + [("ci", p) for p in PCIS]
KS = (1, 3, 5, 7, 9, 11, 15, 21)
SVM_C = (0.1, 1, 10, 100)
SVM_G = (0.1, 1, 10)                                # gamma = g / d
DT_DEPTH = (1, 2, 3, 4, 6, 8, None)
DT_LEAF = (1, 5, 10)
DT_CCP = (0.0, 0.01)
CHI_L = (3, 5)
NAMES = list(data.REGISTRY.keys())


def d_grid(D):
    ds = [d for d in (2, 3, 4, 5) if d < D] + [D]
    return sorted(set(ds))


SELECTOR = "fisher"          # input selection: "fisher" (top-d Fisher scores) or "mrmr" (Pr.mrmr_order)


def prep(X, y, idx_fit, idx_eval, d):
    if SELECTOR == "mrmr":
        order = Pr.mrmr_order(X[idx_fit], y[idx_fit])
    else:
        order = np.argsort(-Pr.fisher_scores(X[idx_fit], y[idx_fit]), kind="stable")
    feats = np.sort(order[:d])
    st = Pr.Standardizer().fit(X[idx_fit][:, feats])
    return st.transform(X[idx_fit][:, feats]), st.transform(X[idx_eval][:, feats]), feats, st


def useed(di, r, G, phase):
    return 7919 * di + 104729 * r + 31 * G + phase


def zeta_of(lam, n, G):
    return 0.0 if lam == 0 else lam * n / G


def make_model(cfg, C, seed):
    m = cfg[0]
    if m == "KNN":
        return SkWrap("KNN", k=cfg[2])
    if m == "SVM":
        return SkWrap("SVM", C=cfg[2], gamma=cfg[3], seed=seed)
    if m == "DT":
        return SkWrap("DT", max_depth=cfg[2], min_samples_leaf=cfg[3], ccp_alpha=cfg[4], seed=seed)
    if m == "Chi":
        return ChiFRBCS(L=cfg[2])
    if m == "SFC":
        return SFC(G=cfg[2], seed=seed)
    raise ValueError(m)


def validation_table(di, X, y, C, tr, va, r):
    """Validation accuracy of every configuration of every method (fitted on training)."""
    rows = []   # (cfg, acc)
    D = X.shape[1]
    ntr = len(tr)
    for d in d_grid(D):
        Xtr, Xva, _, _ = prep(X, y, tr, va, d)
        ytr, yva = y[tr], y[va]
        # --- PFC family (GK: lambda = 0; GKFP: lambda > 0) ---
        for G in (C, 2 * C, 3 * C):
            if G > ntr // 2:
                continue
            U0 = init_partition(ntr, G, useed(di, r, G, 0))
            for lam, s in [(0.0, s) for s in range(N_RESTART)] + [(l, 0) for l in LAMBDAS]:
                U0s = U0 if s == 0 else init_partition(ntr, G, useed(di, r, G, 0) + 1000003 * s)
                try:
                    cl = gkfp(Xtr, G, zeta=zeta_of(lam, ntr, G), U0=U0s)
                except Exception:
                    continue
                for cov in (("diag", "full") if s == 0 else ("diag",)):
                    base = PFC(G, cov=cov, clustering=cl).fit_antecedents(Xtr)
                    la_va = base.log_activation(Xva)
                    for ir, par in IRS:
                        base.ideal, base.par = ir, par
                        base.fit_consequents(Xtr, ytr, C)
                        pred = np.argmax(base.predict_proba(None, la_va), axis=1)
                        rows.append((("PFC", d, G, lam, cov, ir, par, s), float(np.mean(pred == yva))))
            # --- SFC with the same initial partition ---
            try:
                m = SFC(G, seed=useed(di, r, G, 0)).fit(Xtr, ytr, C)
                rows.append((("SFC", d, G), float(np.mean(m.predict(Xva) == yva))))
            except Exception:
                pass
        for L in CHI_L:
            m = ChiFRBCS(L).fit(Xtr, ytr, C)
            rows.append((("Chi", d, L), float(np.mean(m.predict(Xva) == yva))))
        for k in KS:
            if k <= ntr:
                m = SkWrap("KNN", k=k).fit(Xtr, ytr, C)
                rows.append((("KNN", d, k), float(np.mean(m.predict(Xva) == yva))))
        for c in SVM_C:
            for g in SVM_G:
                m = SkWrap("SVM", C=c, gamma=g, seed=r).fit(Xtr, ytr, C)
                rows.append((("SVM", d, c, g), float(np.mean(m.predict(Xva) == yva))))
        for dep in DT_DEPTH:
            for leaf in DT_LEAF:
                for ccp in DT_CCP:
                    m = SkWrap("DT", max_depth=dep, min_samples_leaf=leaf, ccp_alpha=ccp, seed=r).fit(Xtr, ytr, C)
                    rows.append((("DT", d, dep, leaf, ccp), float(np.mean(m.predict(Xva) == yva))))
    return rows


def variants(D, C):
    """name -> predicate on configuration tuples. 'Main' variants restrict d <= 5."""
    small = lambda c: c[1] <= 5 or c[1] == D and D <= 5
    IRset = lambda c: not (c[5] == "ci" and c[6] == 1.0)
    conv = lambda c: c[5] == "ci" and c[6] == 1.0
    V = {
        # proposed method and ablation (diagonal = interpretable rules)
        "PFC":        lambda c: c[0] == "PFC" and small(c) and c[3] > 0 and c[4] == "diag" and IRset(c),
        "GKFP-conv":  lambda c: c[0] == "PFC" and small(c) and c[3] > 0 and c[4] == "diag" and conv(c),
        "GK-IR":      lambda c: c[0] == "PFC" and small(c) and c[3] == 0 and c[7] == 0 and c[4] == "diag" and IRset(c),
        "GK-conv":    lambda c: c[0] == "PFC" and small(c) and c[3] == 0 and c[7] == 0 and c[4] == "diag" and conv(c),
        "GKx5-IR":    lambda c: c[0] == "PFC" and small(c) and c[3] == 0 and c[4] == "diag" and IRset(c),
        "GKx5-conv":  lambda c: c[0] == "PFC" and small(c) and c[3] == 0 and c[4] == "diag" and conv(c),
        "GKFP-alpha": lambda c: c[0] == "PFC" and small(c) and c[3] > 0 and c[4] == "diag" and c[5] == "alpha",
        "GKFP-CI":    lambda c: c[0] == "PFC" and small(c) and c[3] > 0 and c[4] == "diag" and c[5] == "ci" and c[6] > 1,
        "PFC-full":   lambda c: c[0] == "PFC" and small(c) and c[3] > 0 and c[4] == "full" and IRset(c),
        "PFC-full-conv": lambda c: c[0] == "PFC" and small(c) and c[3] > 0 and c[4] == "full" and conv(c),
        # competitors on the same candidate inputs
        "SFC": lambda c: c[0] == "SFC" and small(c),
        "Chi": lambda c: c[0] == "Chi" and small(c),
        "KNN": lambda c: c[0] == "KNN" and small(c),
        "SVM": lambda c: c[0] == "SVM" and small(c),
        "DT":  lambda c: c[0] == "DT" and small(c),
        "DT-d2": lambda c: c[0] == "DT" and small(c) and c[2] is not None and c[2] <= 2,
        "DT-d3": lambda c: c[0] == "DT" and small(c) and c[2] is not None and c[2] <= 3,
    }
    # fixed number of attributes (accuracy / complexity trade-off), 'all' = D
    for dd in (2, 3, 5, "all"):
        dv = D if dd == "all" else min(dd, D)
        for meth in ("KNN", "SVM", "DT", "SFC", "Chi"):
            V[f"{meth}@d={dd}"] = (lambda meth, dv: lambda c: c[0] == meth and c[1] == dv)(meth, dv)
        V[f"PFC@d={dd}"] = (lambda dv: lambda c: c[0] == "PFC" and c[1] == dv and c[3] > 0 and c[4] == "diag" and IRset(c))(dv)
        V[f"GK-conv@d={dd}"] = (lambda dv: lambda c: c[0] == "PFC" and c[1] == dv and c[3] == 0 and c[7] == 0 and c[4] == "diag" and conv(c))(dv)
    # fixed number of rules
    for k in (1, 2, 3):
        V[f"PFC@G={k}C"] = (lambda k: lambda c: c[0] == "PFC" and small(c) and c[2] == k * C and c[3] > 0 and c[4] == "diag" and IRset(c))(k)
    return V


def evaluate(di, X, y, C, fit, te, r, cfg, phase):
    """Fit configuration cfg on rows `fit` and test on `te`.
    phase 0: fit = training set (reproduces exactly the model scored on validation);
    phase 1: fit = training + validation (refit protocol)."""
    d = cfg[1]
    Xf, Xte, feats, st = prep(X, y, fit, te, d)
    yf, yte = y[fit], y[te]
    extra = {}
    if cfg[0] == "PFC":
        _, d, G, lam, cov, ir, par, rs = cfg
        seed = useed(di, r, G, phase) + 1000003 * rs
        m = PFC(G, zeta=zeta_of(lam, len(fit), G), ideal=ir, par=par, cov=cov, seed=seed).fit(Xf, yf, C)
        proba = m.predict_proba(Xte); pred = np.argmax(proba, 1)
        nr = m.n_rules; ncond = nr * d
        extra = dict(iters=m.clustering["iter"])
    else:
        seed = useed(di, r, cfg[2], phase) if cfg[0] == "SFC" else r
        m = make_model(cfg, C, seed).fit(Xf, yf, C)
        pred = m.predict(Xte)
        if cfg[0] == "SVM":
            proba = np.zeros((len(te), C))
            ncv = min(5, int(np.bincount(yf)[np.unique(yf)].min()))
            if ncv >= 2:    # Platt scaling with internal stratified CV
                cal = CalibratedClassifierCV(SVC(C=cfg[2], gamma=cfg[3] / d, kernel="rbf", random_state=r),
                                             method="sigmoid", cv=ncv, ensemble=False).fit(Xf, yf)
                proba[:, cal.classes_] = cal.predict_proba(Xte)
            else:           # a class with a single training example: no calibration possible
                proba[np.arange(len(te)), pred] = 1.0
                extra = dict(uncalibrated=True)
        else:
            proba = m.predict_proba(Xte)
        nr, ncond = m.complexity()
    res = Pr.metrics(yte, proba, pred, C)
    res.update(n_rules=nr, n_cond=ncond, feats=tuple(int(f) for f in feats), **extra)
    return res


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
        rows = validation_table(di, X, y, C, tr, va, r)
        cache = {}
        sel = {}
        for vname, pred in V.items():
            cand = [(c, a) for c, a in rows if pred(c)]
            if not cand:
                continue
            best = max(range(len(cand)), key=lambda i: (cand[i][1], -i))   # ties -> first in grid order
            cfg, vacc = cand[best]
            if cfg not in cache:
                cache[cfg] = (evaluate(di, X, y, C, tr, te, r, cfg, 0),
                              evaluate(di, X, y, C, np.concatenate([tr, va]), te, r, cfg, 1))
            sel[vname] = dict(cfg=cfg, val_acc=vacc, test=cache[cfg][0], refit=cache[cfg][1])
        out.append(dict(run=r, sel=sel, val=rows, n=(len(tr), len(va), len(te))))
        print(f"[{name}] run {r} done ({time.time() - t0:.0f}s) PFC={sel['PFC']['test']['acc']:.3f} SVM={sel['SVM']['test']['acc']:.3f}", flush=True)
    return dict(name=name, D=D, C=C, N=len(y), N_full=n_full, runs=out, names=names)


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
    # heaviest first
    cost = {n: 0 for n in todo}
    for n in todo:
        Xn, yn, _, _ = data.load(n)
        cost[n] = len(yn) * (min(Xn.shape[1], 60) + 10) * (yn.max() + 1)
    todo = sorted(todo, key=lambda n: -cost[n])
    nproc = int(os.environ.get("NPROC", 2))
    with Pool(nproc) as p:
        for nm in p.imap_unordered(worker, [(n, outdir) for n in todo]):
            print("FINISHED", nm, flush=True)
