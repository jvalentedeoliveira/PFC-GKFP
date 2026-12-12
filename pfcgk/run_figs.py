"""FIGS (fast interpretable greedy-tree sums; Tan et al., 2025, PNAS) under the PFC-R protocol.

Same 30 data sets, the same 10 stratified 50/25/25 splits (seed 1000*di + r) and the same selection rule as
run_pfcr.py: every configuration is fitted on the training set and scored on the validation set; the inputs are the
top-d attributes by Fisher score or by mRMR (d = 2..5, or D when D <= 5), standardized on the fitting set; the best
validation accuracy wins, ties going to the first configuration in grid order (Fisher before mRMR, d ascending,
max_rules ascending). The selected configuration is tested as fitted on the training set (`test`) and refitted on
training + validation (`refit`). FIGS: imodels FIGSClassifier, max_rules (splits in all trees) in {5, 10, 20}.

Probabilities: FIGS predicts the class with the largest sum of tree outputs; its class probabilities are these sums
clipped to [0, 1] and normalized (predict_proba(use_clipped_prediction=True)). imodels' default applies a softmax,
which caps the largest probability at 0.73 for two classes; those metrics are kept under `softmax`.

Seeding: imodels 3.0.4 does not pass random_state to the trees inside FIGS, which then break ties between attributes
with NumPy's global generator, so the same configuration can give different models. Each fit seeds that generator,
and the selected model is checked to reproduce its validation accuracy (the tested model is the validated one).

Variants stored per run, as in run_pfcr.py: FIGS, FIGS-fisher, FIGS@d=2..5, FIGS@d=all.
Sizes: leaves (n_rules) and conditions (n_cond, sum of leaf depths over the trees, as for DT), splits and trees.

python run_figs.py OUT_DIR [data sets]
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

warnings.filterwarnings("ignore")
NAMES = E.NAMES
FIGS_K = (5, 10, 20)
SELECTORS = ("fisher", "mrmr")


def order_of(X, y, idx, sel):
    if sel == "mrmr":
        return np.asarray(Pr.mrmr_order(X[idx], y[idx]))
    return np.argsort(-Pr.fisher_scores(X[idx], y[idx]), kind="stable")


def prep(X, idx_fit, idx_eval, order, d):
    """As run_experiment.prep, with the attribute ranking computed once per fitting set."""
    feats = np.sort(order[:d])
    st = Pr.Standardizer().fit(X[idx_fit][:, feats])
    return st.transform(X[idx_fit][:, feats]), st.transform(X[idx_eval][:, feats]), feats


def fit(k, r, di, Xf, yf):
    from imodels import FIGSClassifier
    np.random.seed(7919 * di + 104729 * r + k)          # see the module docstring
    return FIGSClassifier(max_rules=k, random_state=r).fit(Xf, yf)


def full_proba(m, Z, C, clipped=False):
    pt = np.asarray(m.predict_proba(Z, use_clipped_prediction=True) if clipped else m.predict_proba(Z), float)
    full = np.full((len(Z), C), 0.0 if clipped else 1e-12)
    full[:, np.asarray(m.classes_, int)] = pt
    return full if clipped else full / full.sum(1, keepdims=True)


def size(m):
    leaves = depth_sum = 0

    def walk(node, dep):
        nonlocal leaves, depth_sum
        if node.left is None and node.right is None:
            leaves += 1
            depth_sum += dep
            return
        for ch in (node.left, node.right):
            if ch is not None:
                walk(ch, dep + 1)
    for t in m.trees_:
        walk(t, 0)
    return leaves, depth_sum


def configs(D):
    small_d = [d for d in E.d_grid(D) if d <= 5 or (d == D and D <= 5)]
    out = [("FIGS", d, k, sel) for sel in SELECTORS for d in small_d for k in FIGS_K]
    return out + [("FIGS", D, k, "all") for k in FIGS_K]


def variants(D):
    small = lambda c: c[3] != "all"
    V = {"FIGS": lambda c: small(c), "FIGS-fisher": lambda c: c[3] == "fisher"}
    for dd in (2, 3, 4, 5):
        dv = min(dd, D)
        V[f"FIGS@d={dd}"] = (lambda dv: lambda c: small(c) and c[1] == dv)(dv)
    V["FIGS@d=all"] = lambda c: c[3] == "all"
    return V


def evaluate(X, y, C, fit_idx, te, orders, cfg, r, di, va=None):
    _, d, k, sel = cfg
    o = orders["fisher" if sel == "all" else sel]
    Xf, Xte, feats = prep(X, fit_idx, te, o, d)
    m = fit(k, r, di, Xf, y[fit_idx])
    p = full_proba(m, Xte, C)                            # softmax (imodels default); argmax = largest sum
    pred = np.argmax(p, 1)
    res = Pr.metrics(y[te], full_proba(m, Xte, C, clipped=True), pred, C)
    soft = Pr.metrics(y[te], p, pred, C)
    res["softmax"] = {key: soft[key] for key in ("brier", "nll", "ece")}
    nl, nc = size(m)
    res.update(n_rules=nl, n_cond=nc, n_splits=int(m.complexity_), n_trees=len(m.trees_),
               feats=tuple(int(f) for f in feats))
    if va is not None:       # validation accuracy of this very model (check that it is the validated one)
        _, Xva, _ = prep(X, fit_idx, va, o, d)
        res["val_acc_check"] = float(np.mean(np.argmax(full_proba(m, Xva, C), 1) == y[va]))
    return res


def run_dataset(name):
    di = NAMES.index(name)
    X, y, names, n_full = data.load(name)
    C = int(y.max()) + 1
    D = X.shape[1]
    V = variants(D)
    CF = configs(D)
    out = []
    t0 = time.time()
    for r in range(10):
        tr, va, te = Pr.stratified_split(y, 1000 * di + r)
        fitrv = np.sort(np.concatenate([tr, va]))
        o_tr = {s: order_of(X, y, tr, s) for s in SELECTORS}
        o_rv = {s: order_of(X, y, fitrv, s) for s in SELECTORS}
        rows = []
        for cfg in CF:
            _, d, k, sel = cfg
            Xtr, Xva, _ = prep(X, tr, va, o_tr["fisher" if sel == "all" else sel], d)
            m = fit(k, r, di, Xtr, y[tr])
            rows.append((cfg, float(np.mean(np.argmax(full_proba(m, Xva, C), 1) == y[va]))))
        cache, sel = {}, {}
        for vname, pred in V.items():
            cand = [(c, a) for c, a in rows if pred(c)]
            if not cand:
                continue
            best = max(range(len(cand)), key=lambda i: (cand[i][1], -i))
            cfg, vacc = cand[best]
            if cfg not in cache:
                cache[cfg] = (evaluate(X, y, C, tr, te, o_tr, cfg, r, di, va), evaluate(X, y, C, fitrv, te, o_rv, cfg, r, di))
                assert abs(cache[cfg][0]["val_acc_check"] - vacc) < 1e-12, (name, r, cfg)
            sel[vname] = dict(cfg=cfg, val_acc=vacc, test=cache[cfg][0], refit=cache[cfg][1])
        out.append(dict(run=r, sel=sel, val=rows, n=(len(tr), len(va), len(te))))
        print(f"[{name}] run {r} ({time.time() - t0:.0f}s) FIGS={sel['FIGS']['test']['acc']:.3f}", flush=True)
    return dict(name=name, D=D, C=C, N=len(y), N_full=n_full, runs=out, names=names, protocol="hold-out, PFC-R; FIGS",
                figs_proba="clipped")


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
