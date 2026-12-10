"""Competing classifiers with a common interface: fit(X, y, C), predict(X),
predict_proba(X), complexity() -> (n_rules, n_conditions)."""
import numpy as np
from scipy.special import logsumexp
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from gkfp import init_partition


def _full_proba(proba, classes, C):
    out = np.zeros((proba.shape[0], C))
    out[:, classes] = proba
    return out


class SkWrap:
    def __init__(self, kind, seed=0, **hp):
        self.kind, self.hp, self.seed = kind, hp, seed

    def fit(self, X, y, C):
        self.C = C
        if self.kind == "KNN":
            k = min(self.hp["k"], len(y))
            self.m = KNeighborsClassifier(n_neighbors=k)
        elif self.kind == "SVM":
            self.m = SVC(C=self.hp["C"], gamma=self.hp["gamma"] / X.shape[1], kernel="rbf",
                         probability=self.hp.get("proba", False), random_state=self.seed)
        elif self.kind == "DT":
            self.m = DecisionTreeClassifier(max_depth=self.hp["max_depth"],
                                            min_samples_leaf=self.hp["min_samples_leaf"],
                                            ccp_alpha=self.hp.get("ccp_alpha", 0.0),
                                            random_state=self.seed)
        self.m.fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X)

    def predict_proba(self, X):
        return _full_proba(self.m.predict_proba(X), self.m.classes_, self.C)

    def complexity(self):
        if self.kind == "DT":
            t = self.m.tree_
            depth = np.zeros(t.node_count, dtype=int)
            for i in range(t.node_count):          # nodes are stored parent-before-child
                for ch in (t.children_left[i], t.children_right[i]):
                    if ch != -1:
                        depth[ch] = depth[i] + 1
            leaves = t.children_left == -1
            return int(leaves.sum()), int(depth[leaves].sum())
        return np.nan, np.nan


class SFC:
    """Supervised fuzzy clustering classifier of Abonyi & Szeifert (2003):
    p(x, c) = sum_l p(r_l) N(x; v_l, diag(s_l^2)) p(c | r_l), fitted by EM; each component
    is a rule 'if x1 is A_l1 and ... then c1 with p(c1|r_l), ...' (same rule form as the PFC)."""

    def __init__(self, G, gamma=1e-4, seed=0, max_iter=200, tol=1e-6):
        self.G, self.gamma, self.seed, self.max_iter, self.tol = G, gamma, seed, max_iter, tol

    def _logN(self, X):
        z = (X[:, None, :] - self.mu[None]) ** 2 / self.var[None]
        return -0.5 * (z.sum(2) + np.sum(np.log(2 * np.pi * self.var), axis=1)[None])

    def fit(self, X, y, C):
        """EM from N_START random partitions (gkfp.N_START); keeps the run with the highest training log-likelihood."""
        import gkfp as _G
        best = None
        for s in range(_G.N_START):
            self._fit_once(X, y, C, self.seed + 104651 * s)
            if best is None or self.ll > best[0]:
                best = (self.ll, self.pi.copy(), self.mu.copy(), self.var.copy(), self.P.copy(), self.active.copy())
        self.ll, self.pi, self.mu, self.var, self.P, self.active = best
        return self

    def _fit_once(self, X, y, C, seed):
        n, d = X.shape
        self.C = C
        H = init_partition(n, self.G, seed)
        Y = np.eye(C)[y]
        ll_old = -np.inf
        for it in range(self.max_iter):
            Nk = H.sum(0) + 1e-12
            self.pi = Nk / n
            self.mu = H.T @ X / Nk[:, None]
            self.var = H.T @ (X ** 2) / Nk[:, None] - self.mu ** 2
            self.var = np.maximum(self.var, 0) + self.gamma
            self.P = (H.T @ Y) / Nk[:, None]
            lj = np.log(self.pi)[None] + self._logN(X) + np.log(self.P[:, y].T + 1e-12)
            ll = logsumexp(lj, axis=1)
            H = np.exp(lj - ll[:, None])
            ll = ll.sum()
            if abs(ll - ll_old) <= self.tol * abs(ll):
                break
            ll_old = ll
        self.ll = float(ll)
        self.active = self.pi > 1e-3 / self.G
        return self

    def predict_proba(self, X):
        lb = np.log(self.pi)[None] + self._logN(X)
        lb[:, ~self.active] = -np.inf
        post = np.exp(lb - logsumexp(lb, axis=1, keepdims=True))
        return post @ self.P

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def complexity(self):
        nr = int(self.active.sum())
        return nr, nr * self.mu.shape[1]


class ChiFRBCS:
    """Grid-based fuzzy rule-based classifier (Chi et al., 1996) with L uniformly distributed
    triangular linguistic terms per attribute, product t-norm, penalized certainty factor
    rule weights (Ishibuchi & Yamamoto, 2005) and single-winner-rule inference."""

    def __init__(self, L=3, seed=0):
        self.L = L

    def _mu(self, X):
        # memberships (n, d, L) of uniformly distributed triangular terms on [lo, hi]
        Z = (np.clip(X, self.lo, self.hi) - self.lo) / (self.hi - self.lo) * (self.L - 1)
        centres = np.arange(self.L)
        return np.clip(1 - np.abs(Z[:, :, None] - centres[None, None, :]), 0, 1)

    def _match(self, X):
        mu = self._mu(X)                                  # (n, d, L)
        n, d, _ = mu.shape
        logm = np.zeros((n, self.ante.shape[0]))
        with np.errstate(divide="ignore"):
            for k in range(d):
                logm += np.log(mu[:, k, :][:, self.ante[:, k]])
        return logm                                         # log matching degree (n, R)

    def fit(self, X, y, C):
        self.C = C
        self.lo, self.hi = X.min(0), X.max(0)
        self.hi = np.where(self.hi > self.lo, self.hi, self.lo + 1)
        lab = np.argmax(self._mu(X), axis=2)               # label of highest membership
        self.ante, inv = np.unique(lab, axis=0, return_inverse=True)
        m = np.exp(self._match(X))                         # (n, R)
        Y = np.eye(C)[y]
        S = m.T @ Y                                         # (R, C) compatibility per class
        tot = S.sum(1)
        self.cls = np.argmax(S, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            rw = (2 * S[np.arange(len(S)), self.cls] - tot) / tot      # penalized certainty factor
        keep = np.isfinite(rw) & (rw > 0)
        self.ante, self.cls, self.rw = self.ante[keep], self.cls[keep], rw[keep]
        self.prior = np.bincount(y, minlength=C) / len(y)
        return self

    def _scores(self, X):
        return np.exp(self._match(X)) * self.rw[None]       # (n, R)

    def predict(self, X):
        s = self._scores(X)
        win = np.argmax(s, axis=1)
        pred = self.cls[win]
        none = s.max(axis=1) <= 0
        pred[none] = np.argmax(self.prior)
        return pred

    def predict_proba(self, X):
        """Class degrees of the additive combination, normalized (used only for calibration)."""
        s = self._scores(X)
        out = np.zeros((X.shape[0], self.C))
        for c in range(self.C):
            out[:, c] = s[:, self.cls == c].sum(1)
        tot = out.sum(1, keepdims=True)
        out = np.where(tot > 0, out / np.where(tot > 0, tot, 1), self.prior[None])
        return out

    def complexity(self):
        return len(self.cls), len(self.cls) * self.ante.shape[1]
