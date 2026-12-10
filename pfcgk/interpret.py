"""Interpretability evidence.

1. Semantic properties of the projected membership functions of the selected PFC
   (and SFC) rule bases on every data set/run: coverage of each attribute domain and
   maximum pairwise similarity (Jaccard) of the membership functions of an attribute.
2. A worked example (Wine, run 0): rule base in original units, membership-function
   figure and explanation of individual decisions.
3. Clustering properties of GK vs GKFP (same initial partitions): stability across
   initialisations (adjusted Rand index), conditioning of the cluster covariances.

python interpret.py RESULTS_DIR OUT_DIR
"""
import os, sys, json, pickle
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, protocol as Pr
import run_experiment as E
from gkfp import PFC, gkfp, init_partition
from models import SFC


def reproduce(name, run, cfg):
    """Rebuild the model exactly as it was scored on validation/test (fitted on training)."""
    di = E.NAMES.index(name)
    X, y, names, _ = data.load(name)
    C = int(y.max()) + 1
    tr, va, te = Pr.stratified_split(y, 1000 * di + run)
    d = cfg[1]
    Xtr, Xte, feats, st = E.prep(X, y, tr, te, d)
    if cfg[0] == "PFC":
        _, d, G, lam, cov, ir, par, rs = cfg
        m = PFC(G, zeta=E.zeta_of(lam, len(tr), G), ideal=ir, par=par, cov=cov,
                seed=E.useed(di, run, G, 0) + 1000003 * rs).fit(Xtr, y[tr], C)
        mu, var, active = m.v, m.var, m.active
    else:
        m = SFC(cfg[2], seed=E.useed(di, run, cfg[2], 0)).fit(Xtr, y[tr], C)
        mu, var, active = m.mu, m.var, m.active
    return dict(model=m, X=X, y=y, names=names, tr=tr, va=va, te=te, feats=feats, st=st,
                Xtr=Xtr, Xte=Xte, C=C, mu=mu[active], var=var[active], idx=np.flatnonzero(active))


def semantic(mu, var, Xtr, ngrid=400):
    """Per attribute: coverage = fraction of the training range where max_j mu_j >= 0.5;
    sim = max pairwise Jaccard similarity between the rule membership functions."""
    cov, sim = [], []
    for k in range(Xtr.shape[1]):
        g = np.linspace(Xtr[:, k].min(), Xtr[:, k].max(), ngrid)
        M = np.exp(-0.5 * (g[None] - mu[:, k][:, None]) ** 2 / var[:, k][:, None])   # (R, ngrid)
        cov.append(float(np.mean(M.max(0) >= 0.5)))
        s = 0.0
        for i in range(len(M)):
            for j in range(i + 1, len(M)):
                s = max(s, np.minimum(M[i], M[j]).sum() / np.maximum(M[i], M[j]).sum())
        sim.append(float(s))
    return float(np.mean(cov)), float(np.mean(sim)), float(np.max(sim)) if sim else np.nan


def chi_semantic(L, ngrid=400):
    g = np.linspace(0, 1, ngrid)
    c = np.linspace(0, 1, L)
    M = np.clip(1 - np.abs(g[None] - c[:, None]) * (L - 1), 0, 1)
    s = max(np.minimum(M[i], M[i + 1]).sum() / np.maximum(M[i], M[i + 1]).sum() for i in range(L - 1))
    return float(np.mean(M.max(0) >= 0.5)), float(s)


def semantic_all(R):
    rows = []
    for name, res in R.items():
        for run in res["runs"]:
            for v in ("PFC", "SFC", "GK-conv"):
                cfg = run["sel"][v]["cfg"]
                rp = reproduce(name, run["run"], cfg)
                c, s, smax = semantic(rp["mu"], rp["var"], rp["Xtr"])
                rows.append(dict(dataset=name, run=run["run"], method=v, d=cfg[1], rules=len(rp["mu"]),
                                 coverage=c, sim=s, sim_max=smax))
    return pd.DataFrame(rows)


def stability(names, G_mult=2, d=3, lam=(0.25, 1.0), n_init=5):
    """GK vs GKFP on the training part of run 0, Fisher-selected d attributes:
    mean pairwise ARI of the hard partitions over n_init initialisations, and the
    median log10 condition number of the cluster covariance matrices (data block)."""
    rows = []
    for name in names:
        di = E.NAMES.index(name)
        X, y, _, _ = data.load(name)
        C = int(y.max()) + 1
        tr, va, te = Pr.stratified_split(y, 1000 * di)
        dd = min(d, X.shape[1])
        Xtr, _, _, _ = E.prep(X, y, tr, va, dd)
        G = G_mult * C
        for tag, lm in [("GK", 0.0)] + [(f"GKFP({l})", l) for l in lam]:
            parts, conds, mineig = [], [], []
            for s in range(n_init):
                U0 = init_partition(len(tr), G, 977 * di + s)
                cl = gkfp(Xtr, G, zeta=E.zeta_of(lm, len(tr), G), U0=U0)
                parts.append(np.argmax(cl["U"], 1))
                Fd = cl["F"][:, :dd, :dd]
                ev = np.linalg.eigvalsh(Fd)
                conds.append(np.median(np.log10(ev[:, -1] / ev[:, 0])))
                mineig.append(ev[:, 0].min())
            ari = [adjusted_rand_score(parts[i], parts[j]) for i in range(n_init) for j in range(i + 1, n_init)]
            rows.append(dict(dataset=name, method=tag, d=dd, ari=float(np.mean(ari)), logcond=float(np.mean(conds)),
                             min_eig=float(np.min(mineig))))
        # prototype spread with all attributes vs d attributes (collapse towards the barycenter)
        if X.shape[1] > dd:
            for dsel in (dd, X.shape[1]):
                Xs, _, _, _ = E.prep(X, y, tr, va, dsel)
                spread = []
                for s in range(n_init):
                    cl = gkfp(Xs, G, zeta=0.0, U0=init_partition(len(tr), G, 977 * di + s))
                    spread.append(np.sqrt(np.mean(cl["V"] ** 2)))
                rows.append(dict(dataset=name, method=f"GK-spread-d{'all' if dsel > dd else dd}", d=dsel,
                                 spread=float(np.mean(spread))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import analyze as A
    resdir, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    R = A.load_all(resdir)
    what = sys.argv[3] if len(sys.argv) > 3 else "all"
    if what in ("all", "semantic"):
        df = semantic_all(R)
        df.to_csv(os.path.join(outdir, "semantic.csv"), index=False)
        print(df.groupby("method")[["rules", "d", "coverage", "sim", "sim_max"]].mean())
        for L in (3, 5):
            print("Chi L=%d coverage/sim" % L, chi_semantic(L))
    if what in ("all", "stability"):
        st = stability(list(R.keys()))
        st.to_csv(os.path.join(outdir, "stability.csv"), index=False)
        print(st.groupby("method")[["ari", "logcond", "min_eig"]].mean())
