"""Baselines tuned for probability estimates (robustness check for the probability-centred claims).

Same 10 splits and 5 CV folds as run_cv.py, same Fisher-selected inputs (d <= 5). KNN, decision trees
(unrestricted and depth <= 3, <= 2) and Chi-FRBCS are given probability-smoothing options and every
hyperparameter, smoothing included, is selected by the mean CV log-loss (ties: first in grid order).
Smoothing options:
  raw      the model's own estimate (vote fractions, leaf frequencies, normalized class degrees)
  laplace  (n_c + 1) / (n + C) for KNN votes and DT leaf counts
  eps      (1 - eps) * raw + eps * training class prior, eps in EPS
The selected model is refitted on the whole fitting set and tested once.

python prob_baselines.py OUT_DIR [data sets]
"""
import os
import sys
import time
import pickle
import warnings
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier
import data
import protocol as Pr
import run_experiment as E
from models import ChiFRBCS
from run_cv import stratified_folds, KS, DT_DEPTH, DT_LEAF, DT_CCP, N_RUNS, K_FOLDS

warnings.filterwarnings("ignore")
KS_ALL = tuple(KS) + (45, 61)
CHI_ALL = (3, 5, 7, 9, 11)
EPS = (0.001, 0.01, 0.03, 0.1, 0.3, 0.5)
NAMES = E.NAMES


def nll(y, p):
    p = p / p.sum(1, keepdims=True)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-6, 1))))


def smooth_variants(raw, prior, counts=None, n=None):
    """Yield (option, probabilities) for one model's raw estimate."""
    yield ("raw",), raw
    if counts is not None:
        C = raw.shape[1]
        yield ("laplace",), (counts + 1.0) / (n[:, None] + C)
    for e in EPS:
        yield ("eps", e), (1 - e) * raw + e * prior[None]


def knn_family(Xtr, ytr, Xev, C, prior):
    kmax = min(max(KS_ALL), len(ytr))
    idx = NearestNeighbors(n_neighbors=kmax).fit(Xtr).kneighbors(Xev, return_distance=False)
    lab = ytr[idx]
    for k in KS_ALL:
        if k > len(ytr):
            continue
        counts = np.stack([(lab[:, :k] == c).sum(1) for c in range(C)], 1).astype(float)
        raw = counts / k
        for opt, p in smooth_variants(raw, prior, counts, np.full(len(Xev), float(k))):
            yield ("KNN", k) + opt, p, None


def dt_family(Xtr, ytr, Xev, C, prior, seed):
    for dep in DT_DEPTH:
        for leaf in DT_LEAF:
            for ccp in DT_CCP:
                m = DecisionTreeClassifier(max_depth=dep, min_samples_leaf=leaf, ccp_alpha=ccp,
                                           random_state=seed).fit(Xtr, ytr)
                t = m.tree_
                val = t.value[:, 0, :]
                frac = val / val.sum(1, keepdims=True)
                cnt_nodes = frac * t.n_node_samples[:, None]
                full = np.zeros((t.node_count, C))
                full[:, m.classes_] = cnt_nodes
                lv = m.apply(Xev)
                counts = full[lv]
                n = counts.sum(1)
                raw = counts / n[:, None]
                depth = np.zeros(t.node_count, dtype=int)
                for i in range(t.node_count):          # nodes are stored parent-before-child
                    for ch in (t.children_left[i], t.children_right[i]):
                        if ch != -1:
                            depth[ch] = depth[i] + 1
                isleaf = t.children_left == -1
                size = (int(isleaf.sum()), int(depth[isleaf].sum()))
                for opt, p in smooth_variants(raw, prior, counts, n):
                    yield ("DT", dep, leaf, ccp) + opt, p, size


def chi_family(Xtr, ytr, Xev, C, prior):
    for L in CHI_ALL:
        m = ChiFRBCS(L).fit(Xtr, ytr, C)
        raw = m.predict_proba(Xev)
        for opt, p in smooth_variants(raw, prior):
            yield ("Chi", L) + opt, p, m


def all_probas(Xtr, ytr, Xev, C, seed):
    prior = np.bincount(ytr, minlength=C) / len(ytr)
    yield from knn_family(Xtr, ytr, Xev, C, prior)
    yield from dt_family(Xtr, ytr, Xev, C, prior, seed)
    yield from chi_family(Xtr, ytr, Xev, C, prior)


VARIANTS = {"KNN": lambda c: c[0] == "KNN",
            "DT": lambda c: c[0] == "DT",
            "DT-d3": lambda c: c[0] == "DT" and c[2] is not None and c[2] <= 3,
            "DT-d2": lambda c: c[0] == "DT" and c[2] is not None and c[2] <= 2,
            "Chi": lambda c: c[0] == "Chi"}


def run_dataset(name):
    di = NAMES.index(name)
    X, y, _, _ = data.load(name)
    C = int(y.max()) + 1
    D = X.shape[1]
    ds = [d for d in E.d_grid(D) if d <= 5 or d == D and D <= 5]
    out = []
    t0 = time.time()
    for r in range(N_RUNS):
        tr, va, te = Pr.stratified_split(y, 1000 * di + r)
        fit = np.sort(np.concatenate([tr, va]))
        fold = stratified_folds(y[fit], K_FOLDS, 7 * di + 101 * r + 5)
        scores, order = defaultdict(list), {}
        for k in range(K_FOLDS):
            itr, iva = fit[fold != k], fit[fold == k]
            for d in ds:
                Xtr, Xva, _, _ = E.prep(X, y, itr, iva, d)
                for cfg, p, _ in all_probas(Xtr, y[itr], Xva, C, r):
                    key = (cfg[0], d) + cfg[1:]
                    order.setdefault(key, len(order))
                    scores[key].append(nll(y[iva], p))
        cv = [(c, float(np.mean(s))) for c, s in sorted(scores.items(), key=lambda kv: order[kv[0]]) if len(s) == K_FOLDS]
        sel = {}
        for vname, pred in VARIANTS.items():
            cand = [(c, s) for c, s in cv if pred(c)]
            best = min(range(len(cand)), key=lambda i: (cand[i][1], i))
            cfg, cvn = cand[best]
            d = cfg[1]
            Xf, Xte, _, _ = E.prep(X, y, fit, te, d)
            short = (cfg[0],) + cfg[2:]
            for c2, p, extra in all_probas(Xf, y[fit], Xte, C, r):
                if c2 == short:
                    break
            res = Pr.metrics(y[te], p, np.argmax(p, 1), C)
            if cfg[0] == "DT":
                res.update(n_rules=extra[0], n_cond=extra[1])
            elif cfg[0] == "Chi":
                res.update(n_rules=extra.complexity()[0], n_cond=extra.complexity()[1])
            sel[vname] = dict(cfg=cfg, cv_nll=cvn, test=res)
        out.append(dict(run=r, sel=sel))
        print(f"[{name}] run {r} ({time.time() - t0:.0f}s) KNN={sel['KNN']['test']['nll']:.3f} "
              f"DT={sel['DT']['test']['nll']:.3f} Chi={sel['Chi']['test']['nll']:.3f}", flush=True)
    return dict(name=name, C=C, runs=out)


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
    with Pool(nproc) as p:
        for nm in p.imap_unordered(worker, [(n, outdir) for n in names]):
            print("FINISHED", nm, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or None)
