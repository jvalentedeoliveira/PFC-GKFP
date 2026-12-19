"""Check of the gradients of the penalized negative log-likelihood (Eq. 5; supplementary Section S1).

The gradients of Section S1 are written out here as printed, independently of pfcr.py, for
  a_jk = log sigma_jk,  b_j = log w_j,  theta_j. = softmax(z_j.),
and compared (i) with central finite differences of the objective and (ii) with the gradient that PFCR._obj passes to
L-BFGS-B. Parameters are random; some conditions are switched off (delta_jk = 0), as after pruning.

python check_gradients.py
"""
import numpy as np
from pfcr import PFCR, _softmax


def objective(X, y, C, v, a, b, z, delta, alpha, rho, kappa):
    N = len(y)
    logA = -0.5 * delta[None] * ((X[:, None, :] - v[None]) * np.exp(-a)[None]) ** 2
    pi = _softmax(b[None] + logA.sum(-1), 1)                     # pi_j(x_t)
    th = _softmax(z, 1)                                          # theta_ji
    p = (pi * th[:, y].T).sum(1)                                 # p(y_t | x_t)
    return (-np.mean(np.log(p)) - alpha / N * np.log(th).sum() + rho * (delta * np.exp(-a)).sum()
            + 0.5 * kappa * (b ** 2).sum())


def gradients_S1(X, y, C, v, a, b, z, delta, alpha, rho, kappa):
    """The four gradients of supplementary Section S1, term by term."""
    N = len(y)
    sig = np.exp(a)
    logA = -0.5 * delta[None] * ((X[:, None, :] - v[None]) / sig[None]) ** 2
    pi = _softmax(b[None] + logA.sum(-1), 1)                     # pi_jt
    th = _softmax(z, 1)
    thy = th[:, y].T                                             # theta_{j, y_t}
    p = (pi * thy).sum(1)                                        # p_t
    e = pi * (1.0 - thy / p[:, None])                            # pi_jt (1 - theta_{j,y_t} / p_t)
    D = X[:, None, :] - v[None]
    g_v = delta * (e[:, :, None] * D).sum(0) / N / sig ** 2
    g_a = delta * (e[:, :, None] * D ** 2).sum(0) / N / sig ** 2 - rho * delta / sig
    g_b = e.sum(0) / N + kappa * b
    Y = np.eye(C)[y]
    r = pi * thy / p[:, None]                                    # pi_jt theta_{j,y_t} / p_t
    g_z = -(r[:, :, None] * (Y[:, None, :] - th[None])).sum(0) / N + alpha / N * (C * th - 1.0)
    return g_v, g_a, g_b, g_z


def main(seed=0, N=120, d=3, G=4, C=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, d))
    y = rng.integers(0, C, N)
    v, a = rng.normal(size=(G, d)), rng.normal(scale=0.4, size=(G, d))
    b, z = rng.normal(size=G), rng.normal(size=(G, C))
    delta = (rng.random((G, d)) > 0.25).astype(float)
    alpha, rho, kappa = 1.0, 0.02, 1e-4
    args = (X, y, C)
    g = gradients_S1(*args, v, a, b, z, delta, alpha, rho, kappa)
    # (i) central finite differences
    theta = np.concatenate([v.ravel(), a.ravel(), b, z.ravel()])

    def f(t):
        i = 0
        vv = t[i:i + G * d].reshape(G, d); i += G * d
        aa = t[i:i + G * d].reshape(G, d); i += G * d
        bb = t[i:i + G]; i += G
        return objective(*args, vv, aa, bb, t[i:].reshape(G, C), delta, alpha, rho, kappa)
    h = 1e-6
    fd = np.array([(f(theta + h * e) - f(theta - h * e)) / (2 * h) for e in np.eye(len(theta))])
    an = np.concatenate([x.ravel() for x in g])
    print(f"Section S1 vs finite differences: max abs error {np.abs(an - fd).max():.1e} "
          f"(largest gradient component {np.abs(fd).max():.2f})")
    # (ii) the gradient used by pfcr.py
    m = PFCR(rho=rho, alpha=alpha)
    m.kappa, m.M = kappa, delta
    m.c, m.s, m.b, m.Q = v, a, b, z
    loss, grad = m._obj(theta, X, np.eye(C)[y], True)
    print(f"Section S1 vs pfcr.py: objective difference {abs(loss - f(theta)):.1e}, "
          f"max abs gradient difference {np.abs(grad - an).max():.1e}")


if __name__ == "__main__":
    for s in range(3):
        main(seed=s)
