"""Shared definitions of the experiments: data sets, input selection and standardization, seeds, the competitor
models, the variants of the earlier two-phase designs, and the evaluation of a selected configuration on the test set.

Used by run_baselines.py, run_pfcr.py, run_figs.py and the check scripts.
"""
import os, sys, warnings
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, protocol as Pr
from gkfp import PFC
from models import SkWrap, SFC, ChiFRBCS
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings("ignore")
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
