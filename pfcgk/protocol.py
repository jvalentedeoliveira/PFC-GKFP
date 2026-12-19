"""Evaluation protocol shared by all methods.

Per data set and run r = 0..R-1:
  * stratified split 50/25/25 (train/validation/test), seed = 1000 * dataset_id + r;
  * z-score standardization with statistics of the fitting set;
  * hyperparameters selected by validation accuracy (ties -> first configuration
    in the grid order), every method fitted on the training set with the same split;
  * the selected configuration is refitted on training + validation and evaluated
    once on the test set (accuracy, Brier score, log-loss, ECE, rule-base size);
  * all clustering-based models (GK, GKFP, SFC) start from the same random initial
    partition for a given run and number of rules G.
"""
import numpy as np


def stratified_split(y, seed, frac=(0.5, 0.25)):
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        ic = rng.permutation(np.flatnonzero(y == c))
        n = len(ic)
        ntr = max(1, int(np.floor(frac[0] * n + 0.5)))
        nva = int(np.floor(frac[1] * n + 0.5))
        if ntr + nva > n:
            nva = n - ntr
        tr.append(ic[:ntr]); va.append(ic[ntr:ntr + nva]); te.append(ic[ntr + nva:])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(va)), np.sort(np.concatenate(te))


class Standardizer:
    def fit(self, X):
        self.mu = X.mean(0)
        sd = X.std(0, ddof=1) if len(X) > 1 else np.ones(X.shape[1])
        self.sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd


def fisher_scores(X, y):
    """ANOVA F (Fisher) score of each attribute, computed on the fitting set only."""
    classes = np.unique(y)
    mu = X.mean(0)
    between = sum((y == c).sum() * (X[y == c].mean(0) - mu) ** 2 for c in classes) / max(len(classes) - 1, 1)
    within = sum(((X[y == c] - X[y == c].mean(0)) ** 2).sum(0) for c in classes) / max(len(y) - len(classes), 1)
    return between / np.maximum(within, 1e-12)


def mrmr_order(X, y):
    """Greedy minimum-redundancy maximum-relevance order (FCD form, Ding and Peng 2005): relevance = Fisher score
    normalized by its maximum, redundancy = mean absolute Pearson correlation with the attributes already chosen."""
    F = fisher_scores(X, y)
    rel = F / max(F.max(), 1e-12)
    Xc = X - X.mean(0)
    sd = np.sqrt((Xc ** 2).sum(0))
    R = np.abs((Xc.T @ Xc) / np.maximum(np.outer(sd, sd), 1e-12))
    order = [int(np.argmax(rel))]
    rest = [j for j in range(X.shape[1]) if j != order[0]]
    while rest:
        score = [rel[j] - R[j, order].mean() for j in rest]
        k = rest[int(np.argmax(score))]
        order.append(k)
        rest.remove(k)
    return np.array(order)


def metrics(y, proba, pred, C, n_bins=10):
    Y = np.eye(C)[y]
    p = np.clip(proba, 0, 1)
    s = p.sum(1, keepdims=True)
    p = np.where(s > 0, p / np.where(s > 0, s, 1), 1.0 / C)
    acc = float(np.mean(pred == y))
    brier = float(np.mean(np.sum((p - Y) ** 2, axis=1)))
    pc = np.clip(p[np.arange(len(y)), y], 1e-6, 1)
    nll = float(-np.mean(np.log(pc)))
    conf = p.max(1)
    hit = (p.argmax(1) == y).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mk = bins == b
        if mk.any():
            ece += mk.mean() * abs(hit[mk].mean() - conf[mk].mean())
    return dict(acc=acc, brier=brier, nll=nll, ece=float(ece))
