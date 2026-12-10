"""Refined probabilistic fuzzy classifier (PFC-R).

Rules r_j, j = 1..G:  IF x_1 is A_j1 and ... and x_d is A_jd THEN class c with probability theta_jc,
with Gaussian membership functions A_jk(x) = exp(-0.5 ((x - c_jk) / sigma_jk)^2) (a condition may be absent),
a rule weight w_j = exp(b_j), and the inference of the PFC
    p(c | x) = sum_j pi_j(x) theta_jc,   pi_j(x) = w_j prod_k A_jk(x_k) / sum_l w_l prod_k A_lk(x_k).

Design (all on the training set only):
  1. class-wise initialization: GKFP (multi-start, best objective) on the examples of each class, G_c clusters
     per class; centres = prototypes, widths = sqrt of the diagonal of the data block of F_j;
  2. joint fine-tuning of centres, widths, rule weights and consequents by minimizing the log-loss with a
     Dirichlet prior on each theta_j (alpha pseudo-examples per class and rule) and an L1 penalty rho on the
     inverse widths, which flattens uninformative conditions;
  3. pruning of conditions whose width exceeds the central 95% range of the attribute and of rules with
     negligible weight, followed by a short fine-tuning;
  4. merging of similar membership functions of the same attribute (Jaccard similarity > tau), after which the
     antecedents are frozen and the rule weights and consequents are refitted.
"""
import numpy as np
from scipy.optimize import minimize
from gkfp import gkfp_ms

LOG_SMIN, LOG_SMAX = np.log(0.05), np.log(20.0)


def _softmax(a, axis):
    a = a - a.max(axis=axis, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=axis, keepdims=True)


class PFCR:
    def __init__(self, Gc=2, zeta_rel=0.0, rho=0.0, alpha=1.0, tau=0.6, finetune=True, merge=True, seed=0,
                 maxiter=200, kappa=1e-4, m=2.0, gamma=1e-4, max_iter_gk=100, init="class"):
        self.Gc, self.zeta_rel, self.rho, self.alpha, self.tau = Gc, zeta_rel, rho, alpha, tau
        self.init = init              # "class": GKFP within each class; "all": GKFP on all the data (ablation)
        self.finetune, self.merge, self.seed, self.maxiter, self.kappa = finetune, merge, seed, maxiter, kappa
        self.m, self.gamma, self.max_iter_gk = m, gamma, max_iter_gk
        self.safeguarded = False      # True when the sparsity penalty removed every condition and the fit was redone

    # ------------------------------------------------------------------ initialization
    def _init(self, X, y, C):
        if getattr(self, "init", "class") == "all":
            return self._init_all(X, y, C)
        N, d = X.shape
        cs, ss, bs, qs = [], [], [], []
        for c in range(C):
            Xc = X[y == c]
            nc = len(Xc)
            if nc == 0:
                continue
            g = int(max(1, min(self.Gc, nc // 2)))
            if g == 1 or nc < 3:
                V = Xc.mean(0, keepdims=True)
                S = np.maximum(Xc.std(0, keepdims=True), 0.25) if nc > 1 else np.ones((1, d))
                mass = np.array([1.0])
            else:
                zeta = self.zeta_rel * nc / g
                cl = gkfp_ms(Xc, g, zeta=zeta, seed=self.seed + 7919 * c, m=self.m, gamma=self.gamma,
                             max_iter=self.max_iter_gk)
                V = cl["V"][:, :d]
                S = np.sqrt(np.maximum(np.stack([np.diag(F[:d, :d]) for F in cl["F"]]), 1e-4))
                mass = np.maximum(cl["U"].sum(0), 1e-3)
                mass = mass / mass.sum()
            for j in range(len(V)):
                cs.append(V[j]); ss.append(np.log(np.clip(S[j], 0.05, 20.0)))
                bs.append(np.log(nc / N * mass[j]))
                th = np.full(C, 0.2 / C); th[c] += 0.8
                qs.append(np.log(th))
        self.c, self.s = np.array(cs), np.array(ss)
        self.b, self.Q = np.array(bs), np.array(qs)
        self.M = np.ones_like(self.c)          # active conditions

    def _init_all(self, X, y, C):
        """Ablation: GKFP on all the training data with G = Gc * C clusters (zeta = lam * N / G, focal point at the
        barycenter of all the data); rule weights from the cluster masses and initial consequents from the
        membership-weighted class frequencies, smoothed with the same Dirichlet prior (alpha) as the fine-tuning."""
        N, d = X.shape
        G = int(max(1, min(self.Gc * C, N // 2)))
        if G == 1:
            V = X.mean(0, keepdims=True)
            S = np.maximum(X.std(0, keepdims=True), 0.25)
            U = np.ones((N, 1))
        else:
            cl = gkfp_ms(X, G, zeta=self.zeta_rel * N / G, seed=self.seed, m=self.m, gamma=self.gamma,
                         max_iter=self.max_iter_gk)
            V = cl["V"][:, :d]
            S = np.sqrt(np.maximum(np.stack([np.diag(F[:d, :d]) for F in cl["F"]]), 1e-4))
            U = cl["U"]
        mass = np.maximum(U.sum(0), 1e-3)
        th = (U.T @ np.eye(C)[y] + self.alpha) / (U.sum(0)[:, None] + C * self.alpha)
        self.c, self.s = np.array(V, float), np.log(np.clip(S, 0.05, 20.0))
        self.b, self.Q = np.log(mass / mass.sum()), np.log(th)
        self.M = np.ones_like(self.c)

    # ------------------------------------------------------------------ model
    def _log_act(self, X, c=None, s=None, b=None):
        c = self.c if c is None else c
        s = self.s if s is None else s
        b = self.b if b is None else b
        Z = (X[:, None, :] - c[None]) * np.exp(-s)[None]
        return b[None] - 0.5 * (self.M[None] * Z ** 2).sum(-1)

    def rule_posteriors(self, X):
        return _softmax(self._log_act(X), 1)

    def predict_proba(self, X):
        return self.rule_posteriors(X) @ _softmax(self.Q, 1)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), 1)

    # ------------------------------------------------------------------ objective
    def _unpack(self, v, G, d, C, full):
        if full:
            i = 0
            c = v[i:i + G * d].reshape(G, d); i += G * d
            s = v[i:i + G * d].reshape(G, d); i += G * d
        else:
            c, s, i = self.c, self.s, 0
        b = v[i:i + G]; i += G
        Q = v[i:i + G * C].reshape(G, C)
        return c, s, b, Q

    def _obj(self, v, X, Y, full):
        N, d = X.shape
        G, C = self.Q.shape
        c, s, b, Q = self._unpack(v, G, d, C, full)
        D = X[:, None, :] - c[None]
        es = np.exp(-s)
        Z = D * es[None]
        a = b[None] - 0.5 * (self.M[None] * Z ** 2).sum(-1)
        pi = _softmax(a, 1)
        th = _softmax(Q, 1)
        Pj = th[:, Y.argmax(1)].T                          # theta_{j, y_i}: N x G
        Py = (pi * Pj).sum(1)
        Py = np.maximum(Py, 1e-300)
        R = pi * Pj / Py[:, None]
        loss = -np.mean(np.log(Py)) - (self.alpha / N) * np.log(th).sum() + 0.5 * self.kappa * (b ** 2).sum()
        dA = (pi - R) / N                                  # d loss / d a_ij
        gb = dA.sum(0) + self.kappa * b
        gQ = -(R.T @ Y - R.sum(0)[:, None] * th) / N + (self.alpha / N) * (C * th - 1.0)
        out = []
        if full:
            loss += self.rho * (self.M * es).sum()
            W = dA[:, :, None] * self.M[None]
            gc = (W * D).sum(0) * es ** 2
            gs = (W * D ** 2).sum(0) * es ** 2 - self.rho * self.M * es
            out = [gc.ravel(), gs.ravel()]
        grad = np.concatenate(out + [gb, gQ.ravel()])
        return loss, grad

    def _fit_params(self, X, Y, full, maxiter):
        G, C = self.Q.shape
        d = X.shape[1]
        v0 = np.concatenate(([self.c.ravel(), self.s.ravel()] if full else []) + [self.b, self.Q.ravel()])
        bounds = None
        if full:
            bounds = [(None, None)] * (G * d) + [(LOG_SMIN, LOG_SMAX)] * (G * d) + [(None, None)] * (G + G * C)
        r = minimize(self._obj, v0, args=(X, Y, full), jac=True, method="L-BFGS-B", bounds=bounds,
                     options=dict(maxiter=maxiter))
        self.c, self.s, self.b, self.Q = self._unpack(r.x, G, d, C, full)
        self.c, self.s = np.array(self.c), np.array(self.s)
        self.nit = getattr(self, "nit", 0) + r.nit

    # ------------------------------------------------------------------ simplification
    def _prune(self, X):
        lo, hi = np.percentile(X, 2.5, 0), np.percentile(X, 97.5, 0)
        rng = np.maximum(hi - lo, 1e-6)
        flat = np.exp(self.s) >= rng[None]
        changed = bool((flat & (self.M > 0)).any())
        self.M[flat] = 0.0
        w = self.rule_posteriors(X).mean(0)
        keep = w >= 0.005
        if keep.sum() < len(keep):
            changed = True
            self.c, self.s, self.b, self.Q, self.M = self.c[keep], self.s[keep], self.b[keep], self.Q[keep], self.M[keep]
        return changed

    def _merge(self, X):
        """Merge similar membership functions attribute by attribute (Jaccard similarity on a grid)."""
        d = X.shape[1]
        merged = 0
        for k in range(d):
            g = np.linspace(X[:, k].min(), X[:, k].max(), 200)
            while True:
                act = np.flatnonzero(self.M[:, k] > 0)
                if len(act) < 2:
                    break
                mf = np.exp(-0.5 * ((g[None] - self.c[act, k][:, None]) / np.exp(self.s[act, k])[:, None]) ** 2)
                best, pair = self.tau, None
                for a in range(len(act)):
                    for bb in range(a + 1, len(act)):
                        if abs(self.c[act[a], k] - self.c[act[bb], k]) < 1e-12 and abs(self.s[act[a], k] - self.s[act[bb], k]) < 1e-12:
                            continue                       # already merged (shared set)
                        jac = np.minimum(mf[a], mf[bb]).sum() / max(np.maximum(mf[a], mf[bb]).sum(), 1e-12)
                        if jac > best:
                            best, pair = jac, (act[a], act[bb])
                if pair is None:
                    break
                # members of the two sets (rules already sharing either set move together)
                same = lambda j: np.flatnonzero((self.M[:, k] > 0) & (np.abs(self.c[:, k] - self.c[j, k]) < 1e-12)
                                                & (np.abs(self.s[:, k] - self.s[j, k]) < 1e-12))
                grp = np.union1d(same(pair[0]), same(pair[1]))
                self.c[grp, k] = self.c[grp, k].mean()
                self.s[grp, k] = np.log(np.exp(self.s[grp, k]).mean())
                merged += 1
        return merged

    def _merge_identical(self):
        """Merge rules with identical antecedents (same active conditions and membership functions)."""
        key = lambda j: tuple((k, round(self.c[j, k], 10), round(self.s[j, k], 10)) for k in np.flatnonzero(self.M[j] > 0))
        groups = {}
        for j in range(len(self.b)):
            groups.setdefault(key(j), []).append(j)
        if all(len(g) == 1 for g in groups.values()):
            return 0
        th = _softmax(self.Q, 1)
        keep, nb, nq = [], [], []
        for g in groups.values():
            w = np.exp(self.b[g] - self.b[g].max())
            keep.append(g[0])
            nb.append(self.b[g].max() + np.log(w.sum()))
            nq.append(np.log(np.maximum((w[:, None] * th[g]).sum(0) / w.sum(), 1e-12)))
        n = len(self.b) - len(keep)
        self.c, self.s, self.M = self.c[keep], self.s[keep], self.M[keep]
        self.b, self.Q = np.array(nb), np.array(nq)
        return n

    # ------------------------------------------------------------------ fit
    def fit(self, X, y, C):
        self.C = C
        Y = np.eye(C)[y]
        self._init(X, y, C)
        if self.finetune:
            self._fit_params(X, Y, True, self.maxiter)
            if self._prune(X):
                self._fit_params(X, Y, True, self.maxiter // 2)
            if self.rho > 0 and (self.M.sum() == 0 or len(np.unique(self.predict(X))) == 1):
                # Safeguard: the sparsity penalty left a degenerate classifier, one that assigns every training
                # example to the same class (in particular, a rule base without conditions, which only predicts the
                # class prior). Redo the whole fit, from the same initialization, without the penalty; the result is
                # the model that rho = 0 gives. The fitted model keeps rho = 0, so that later refits match it.
                self.rho_requested, self.rho = self.rho, 0.0
                self.fit(X, y, C)
                self.safeguarded = True
                return self
        else:
            self._fit_params(X, Y, False, self.maxiter)
        if self._merge_identical():
            self._fit_params(X, Y, False, self.maxiter)
        self.n_merged = 0
        if self.merge:
            self.simplify(X, Y)
        return self

    def simplify(self, X, Y):
        """Merge similar membership functions, then rules with identical antecedents, and refit."""
        self.n_merged = self._merge(X)
        if self.n_merged:
            self._merge_identical()
            self._fit_params(X, Y, False, self.maxiter)
        return self

    # ------------------------------------------------------------------ description
    @property
    def n_rules(self):
        return len(self.b)

    def complexity(self):
        return self.n_rules, int(self.M.sum())

    def n_sets(self):
        """Number of distinct fuzzy sets per attribute (after merging)."""
        out = []
        for k in range(self.c.shape[1]):
            act = np.flatnonzero(self.M[:, k] > 0)
            out.append(len({(round(self.c[j, k], 12), round(self.s[j, k], 12)) for j in act}))
        return out

    def mfs(self):
        """Active membership functions: list of (centres, widths) per rule, NaN where the condition is absent."""
        c = np.where(self.M > 0, self.c, np.nan)
        w = np.where(self.M > 0, np.exp(self.s), np.nan)
        return c, w
