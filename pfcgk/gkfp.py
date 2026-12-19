"""Gustafson-Kessel clustering with focal point (GKFP) and the two-phase PFC of the earlier designs.

Vectorized Python port of the authors' R code (validation_against_R/R: GKFP1_NEW.R, fuzeval.R, PrelevantAlpha.R,
PrelevantCI.R), plus the two-phase PFC (GK/GKFP antecedents, conventional or ideal-region consequents) used as the
earlier designs in the paper. PFC-R itself is in pfcr.py; it uses `gkfp_ms` for its class-wise initialization.

`gkfp` reproduces GKFP1_NEW.R step by step (same update order, same stopping rule,
same focal-point embedding in R^{d+1}); the only change is that the initial partition
matrix can be passed in, so that GK and GKFP start from identical initial conditions.
`legacy_*` functions reproduce the original R inference pipeline and are used only to
validate the port against R.
"""
import numpy as np
from scipy.special import logsumexp


def init_partition(n, G, seed):
    """Random initial fuzzy partition (rows sum to one), as in GKFP1_NEW.R."""
    rng = np.random.default_rng(seed)
    U = rng.random((n, G))
    return U / U.sum(axis=1, keepdims=True)


def gkfp(X, G, m=2.0, zeta=0.0, U0=None, max_iter=100, eps=1e-5, gamma=1e-4,
         fp_height=1.0, focal=None, seed=0):
    """Gustafson-Kessel clustering with focal point (zeta > 0) or plain GK (zeta = 0).

    Returns dict with V (G x d prototypes in data space), F (G x q x q regularized
    fuzzy covariances, q = d+1 if zeta > 0), M (G x q x q norm-inducing matrices),
    U (n x G partition), iterations and objective value.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if m <= 1:
        raise ValueError("m must be > 1")
    U = init_partition(n, G, seed) if U0 is None else np.array(U0, dtype=float, copy=True)
    U = U / U.sum(axis=1, keepdims=True)
    if zeta > 0:
        Xw = np.hstack([X, np.zeros((n, 1))])
        fp = X.mean(axis=0) if focal is None else np.asarray(focal, dtype=float)
        FP = np.append(fp, fp_height) if fp.shape[0] == p else fp
    else:
        Xw, FP = X, None
    q = Xw.shape[1]
    I = np.eye(q)
    obj_old = np.inf
    it = 0
    while True:
        it += 1
        Um = U ** m
        S = Um.sum(axis=0)                                   # (G,)
        V = Um.T @ Xw                                        # (G, q)
        if zeta > 0:
            V = (V + zeta * FP[None, :]) / (S + zeta)[:, None]
        else:
            V = V / S[:, None]
        diff = Xw[:, None, :] - V[None, :, :]                # (n, G, q)
        Sk = np.einsum("ng,ngi,ngj->gij", Um, diff, diff)    # (G, q, q)
        if zeta > 0:
            dfp = FP[None, :] - V                            # (G, q)
            Sk = Sk + zeta * np.einsum("gi,gj->gij", dfp, dfp)
            F = Sk / (S + zeta)[:, None, None]
        else:
            F = Sk / S[:, None, None]
        F = F + gamma * I[None]
        sign, logdet = np.linalg.slogdet(F)
        if np.any(sign <= 0) or not np.all(np.isfinite(logdet)):
            raise FloatingPointError("covariance matrix not positive definite")
        Finv = np.linalg.inv(F)
        M = np.exp(logdet / q)[:, None, None] * Finv         # |M_j| = 1 (rho = 1)
        D = np.einsum("ngi,gij,ngj->ng", diff, M, diff)      # (n, G)
        # membership update (with the zero-distance rule of the R code)
        zero = D < np.finfo(float).eps
        Dsafe = np.where(zero, 1.0, D)
        W = Dsafe ** (-1.0 / (m - 1.0))
        Unew = W / W.sum(axis=1, keepdims=True)
        rows0 = zero.any(axis=1)
        if rows0.any():
            Z = zero[rows0].astype(float)
            Unew[rows0] = Z / Z.sum(axis=1, keepdims=True)
        obj = float(np.sum(Um * D))
        if zeta > 0:
            obj += zeta * float(np.einsum("gi,gij,gj->", dfp, M, dfp))
        U = Unew
        if abs(obj - obj_old) < eps or it >= max_iter:
            break
        obj_old = obj
    return dict(V=V[:, :p].copy(), V_aug=V, F=F, M=M, U=U, iter=it, obj=obj, q=q, FP=FP)


# ----------------------------------------------------------------------------
# Original R inference pipeline (used only for validating the port against R)
# ----------------------------------------------------------------------------
def legacy_fuzeval(X, C, M):
    """fuzeval.R: uses diag(M) (metric, not covariance) as variances, rows normalized."""
    G = C.shape[0]
    d = np.array([np.diag(M[j])[: C.shape[1]] for j in range(G)])  # (G, p)
    z = (X[:, None, :] - C[None]) ** 2 / d[None]
    beta = np.exp(-0.5 * z.sum(axis=2))
    return beta / beta.sum(axis=1, keepdims=True)


def legacy_prelevant(beta, label, R, mode, par):
    """PrelevantAlpha.R / PrelevantCI.R consequent matrix P (C x R); label coded 1..C."""
    Cl = int(label.max())
    P = np.zeros((Cl, R))
    for j in range(R):
        b = beta[:, j]
        if mode == "alpha":
            wts = (b >= par).astype(float)
        else:
            wts = np.where(b <= 0.5, 2 ** (par - 1) * b ** par, 1 - 2 ** (par - 1) * (1 - b) ** par)
        card = wts.sum()
        if card > 0:
            for i in range(Cl):
                P[i, j] = wts[label == i + 1].sum() / card
    return P


# ----------------------------------------------------------------------------
# Two-phase probabilistic fuzzy classifier (the earlier designs of the paper)
# ----------------------------------------------------------------------------
def contrast_intensification(a, p):
    return np.where(a <= 0.5, 2 ** (p - 1) * a ** p, 1 - 2 ** (p - 1) * (1 - a) ** p)


# Number of random starts of the clustering. 1 = a single start from init_partition(n, G, seed) (results of the
# previous runs); > 1 = the run with the lowest clustering objective on the training data is kept (start s uses
# seed + 104651 * s, so start 0 is the single-start run). Validation and test data are never used for this choice.
N_START = 1


def gkfp_ms(X, G, zeta=0.0, seed=0, n_start=None, **kw):
    """Multi-start GK/GKFP: the partition with the smallest objective over n_start random starts."""
    n_start = N_START if n_start is None else n_start
    best = None
    for s in range(n_start):
        U0 = init_partition(np.asarray(X).shape[0], G, seed + 104651 * s)
        try:
            cl = gkfp(X, G, zeta=zeta, U0=U0, **kw)
        except Exception:
            if s == n_start - 1 and best is None:
                raise
            continue
        if np.isfinite(cl["obj"]) and (best is None or cl["obj"] < best["obj"]):
            cl["start"] = s
            best = cl
    if best is None:
        raise RuntimeError("no clustering run converged")
    return best


class PFC:
    """Probabilistic fuzzy classifier with GK/GKFP antecedents and Bayesian consequents.

    Antecedent of rule j: product of univariate Gaussian membership functions with centres
    v_j and widths sigma_jk^2 = [F_j]_kk (projection of the cluster on each attribute);
    with cov='full' the multivariate Gaussian with the full data block of F_j is used.
    Consequents: p(c|R_j) estimated on the ideal region R_j, obtained from the normalized
    activation by an alpha-cut (crisp) or by contrast intensification (fuzzy); CI with
    p = 1 is the conventional estimator. Rule weights w_j = p(R_j) |2 pi Sigma_j|^{-1/2};
    inference by weighted averaging (Eq. 4).
    """

    def __init__(self, G, zeta=0.0, ideal="ci", par=1.0, m=2.0, gamma=1e-4, cov="diag",
                 phi=1e-3, seed=0, max_iter=100, clustering=None):
        self.G, self.zeta, self.ideal, self.par = G, zeta, ideal, par
        self.m, self.gamma, self.cov, self.phi, self.seed = m, gamma, cov, phi, seed
        self.max_iter = max_iter
        self.clustering = clustering

    # -- antecedents -------------------------------------------------------
    def fit_antecedents(self, X):
        if self.clustering is None:
            self.clustering = gkfp_ms(X, self.G, zeta=self.zeta, seed=self.seed, m=self.m,
                                      gamma=self.gamma, max_iter=self.max_iter)
        cl = self.clustering
        d = X.shape[1]
        self.v = cl["V"]
        Fd = cl["F"][:, :d, :d]
        if self.cov == "diag":
            self.var = np.array([np.diag(F) for F in Fd])
        else:
            self.S = Fd
            self.Sinv = np.linalg.inv(Fd)
            self.logdetS = np.linalg.slogdet(Fd)[1]
        return self

    def log_activation(self, X):
        """log a_j(x) (antecedent matching, product t-norm), shape (n, G)."""
        if self.cov == "diag":
            z = (X[:, None, :] - self.v[None]) ** 2 / self.var[None]
            return -0.5 * z.sum(axis=2)
        diff = X[:, None, :] - self.v[None]
        return -0.5 * np.einsum("ngi,gij,ngj->ng", diff, self.Sinv, diff)

    def log_norm_const(self):
        if self.cov == "diag":
            return -0.5 * np.sum(np.log(2 * np.pi * self.var), axis=1)
        d = self.v.shape[1]
        return -0.5 * (d * np.log(2 * np.pi) + self.logdetS)

    # -- consequents -------------------------------------------------------
    def ideal_weights(self, la):
        abar = np.exp(la - logsumexp(la, axis=1, keepdims=True))      # normalized activation
        if self.ideal == "alpha":
            return (abar >= self.par).astype(float)
        return contrast_intensification(abar, self.par)

    def fit_consequents(self, X, y, C):
        la = self.log_activation(X)
        R = self.ideal_weights(la)                                     # (n, G) ideal-region degrees
        card = R.sum(axis=0)
        Y = np.eye(C)[y]                                               # (n, C)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.P = (R.T @ Y) / card[:, None]                         # (G, C) = p(c | R_j)
        self.P[card == 0] = 0.0
        pR = card / X.shape[0]
        with np.errstate(divide="ignore"):
            logw = np.log(pR) + self.log_norm_const()
        logw[card == 0] = -np.inf
        self.C = C
        self.card = card
        self.prior = np.bincount(y, minlength=C) / len(y)
        if not np.any(np.isfinite(logw)):                             # every ideal region empty
            self.logw = np.full(len(logw), -np.inf)
            self.active = np.zeros(len(logw), dtype=bool)
            return self
        keep = np.isfinite(logw) & (pR >= self.phi)                   # pruning on rule support p(R_j)
        self.logw = np.where(keep, logw, -np.inf)
        self.active = keep
        return self

    def fit(self, X, y, C=None):
        C = int(y.max()) + 1 if C is None else C
        self.fit_antecedents(X)
        return self.fit_consequents(X, y, C)

    def rule_posteriors(self, X, la=None):
        la = self.log_activation(X) if la is None else la
        lb = la[:, self.active] + self.logw[None, self.active]
        post = np.zeros((la.shape[0], len(self.logw)))
        post[:, self.active] = np.exp(lb - logsumexp(lb, axis=1, keepdims=True))
        return post

    def predict_proba(self, X, la=None):
        n = X.shape[0] if X is not None else la.shape[0]
        if not self.active.any():
            return np.tile(self.prior, (n, 1))
        return self.rule_posteriors(X, la) @ self.P

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    @property
    def n_rules(self):
        return int(self.active.sum())
