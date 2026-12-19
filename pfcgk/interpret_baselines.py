"""Fuzzy-set measures of the earlier designs and SFC, and the clustering-stability analysis (run_baselines.py results).

- semantic: coverage and similarity of the membership functions of the tested PFC, GK-conv and SFC models
  (each model rebuilt exactly as tested: fitted on the training set with the phase-0 seeds);
- stability: GK vs GKFP on the training set of the first split (d = 3, G = 2C, five random initial partitions):
  adjusted Rand index between partitions, condition number of the covariance matrices, membership-function
  coverage and overlap, and the spread of GK prototypes with 3 attributes and with all attributes.

Section 5.2 of the paper quotes the adjusted Rand index (stability.csv); compare_sets.py compares semantic.csv with
the PFC-R measures of interpret_pfcr.py (Section 5.5).

python interpret_baselines.py BASELINES_DIR OUT_DIR [semantic|stability|summary|all]
"""
import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import adjusted_rand_score
import data
import protocol as Pr
import run_experiment as E
from gkfp import PFC, gkfp, init_partition
from models import SFC

warnings.filterwarnings("ignore")


def semantic(mu, var, Xf, ngrid=400):
    """Per attribute: coverage = fraction of the training range where max_j mu_j >= 0.5;
    sim = max pairwise Jaccard similarity between the rule membership functions. Means over the attributes
    (and the largest sim)."""
    cov, sim = [], []
    for k in range(Xf.shape[1]):
        g = np.linspace(Xf[:, k].min(), Xf[:, k].max(), ngrid)
        M = np.exp(-0.5 * (g[None] - mu[:, k][:, None]) ** 2 / var[:, k][:, None])   # (R, ngrid)
        cov.append(float(np.mean(M.max(0) >= 0.5)))
        s = 0.0
        for i in range(len(M)):
            for j in range(i + 1, len(M)):
                s = max(s, np.minimum(M[i], M[j]).sum() / np.maximum(M[i], M[j]).sum())
        sim.append(float(s))
    return float(np.mean(cov)), float(np.mean(sim)), float(np.max(sim)) if sim else np.nan


def reproduce(name, run, cfg):
    """Rebuild the tested hold-out model: fitted on the training set with the phase-0 seeds."""
    di = E.NAMES.index(name)
    X, y, names, _ = data.load(name)
    C = int(y.max()) + 1
    tr, va, te = Pr.stratified_split(y, 1000 * di + run)
    fit = tr                                           # as in run_baselines.py (tested as fitted)
    d = cfg[1]
    Xf, Xte, feats, st = E.prep(X, y, fit, te, d)
    if cfg[0] == "PFC":
        _, d, G, lam, cov, ir, par, rs = cfg
        m = PFC(G, zeta=E.zeta_of(lam, len(fit), G), ideal=ir, par=par, cov=cov,
                seed=E.useed(di, run, G, 0) + 1000003 * rs).fit(Xf, y[fit], C)
        mu, var, active = m.v, m.var, m.active
    else:
        m = SFC(cfg[2], seed=E.useed(di, run, cfg[2], 0)).fit(Xf, y[fit], C)
        mu, var, active = m.mu, m.var, m.active
    return dict(model=m, X=X, y=y, names=names, fit=fit, te=te, feats=feats, st=st, Xf=Xf, Xte=Xte, C=C,
                mu=mu[active], var=var[active], idx=np.flatnonzero(active))


def semantic_all(R):
    rows = []
    for name, res in R.items():
        for run in res["runs"]:
            for v in ("PFC", "SFC", "GK-conv"):
                cfg = run["sel"][v]["cfg"]
                rp = reproduce(name, run["run"], cfg)
                acc = float(np.mean(rp["model"].predict(rp["Xte"]) == rp["y"][rp["te"]]))
                assert abs(acc - run["sel"][v]["test"]["acc"]) < 1e-9, (name, run["run"], v)
                c, s, smax = semantic(rp["mu"], rp["var"], rp["Xf"])
                rows.append(dict(dataset=name, run=run["run"], method=v, d=cfg[1], rules=len(rp["mu"]),
                                 coverage=c, sim=s, sim_max=smax, acc=acc))
    return pd.DataFrame(rows)


def stability(names, d=3, lam=(0.05, 0.25, 1.0), n_init=5):
    rows = []
    for name in names:
        di = E.NAMES.index(name)
        X, y, _, _ = data.load(name)
        C = int(y.max()) + 1
        tr, va, te = Pr.stratified_split(y, 1000 * di)
        fit = tr
        dd = min(d, X.shape[1])
        Xf, _, _, _ = E.prep(X, y, fit, te, dd)
        G = 2 * C
        for tag, lm in [("GK", 0.0)] + [(f"GKFP({l})", l) for l in lam]:
            parts, conds, cov, sim = [], [], [], []
            for s in range(n_init):
                cl = gkfp(Xf, G, zeta=E.zeta_of(lm, len(fit), G), U0=init_partition(len(fit), G, 977 * di + s))
                parts.append(np.argmax(cl["U"], 1))
                ev = np.linalg.eigvalsh(cl["F"][:, :dd, :dd])
                conds.append(np.median(np.log10(ev[:, -1] / ev[:, 0])))
                var = np.stack([np.diag(F[:dd, :dd]) for F in cl["F"]])
                c, sm, _ = semantic(cl["V"], var, Xf)
                cov.append(c)
                sim.append(sm)
            ari = [adjusted_rand_score(parts[i], parts[j]) for i in range(n_init) for j in range(i + 1, n_init)]
            rows.append(dict(dataset=name, method=tag, ari=float(np.mean(ari)), logcond=float(np.mean(conds)),
                             coverage=float(np.mean(cov)), sim=float(np.mean(sim))))
        if X.shape[1] > dd:
            for dsel in (dd, X.shape[1]):
                Xs, _, _, _ = E.prep(X, y, fit, te, dsel)
                sp = [np.sqrt(np.mean(gkfp(Xs, G, zeta=0.0, U0=init_partition(len(fit), G, 977 * di + s))["V"] ** 2))
                      for s in range(n_init)]
                rows.append(dict(dataset=name, method=f"GK-spread-d{'all' if dsel > dd else dd}", spread=float(np.mean(sp))))
    return pd.DataFrame(rows)


def stability_summary(st):
    """Mean adjusted Rand index between the partitions from different initializations, per method, and Wilcoxon
    signed-rank test of each GKFP setting against GK over the data sets (Section 5.2 of the paper)."""
    p = st[st.method.str.startswith("GK") & ~st.method.str.startswith("GK-spread")].pivot(
        index="dataset", columns="method", values="ari")
    K = {"mean_ari": {m: float(p[m].mean()) for m in p.columns}, "wilcoxon_vs_GK": {}}
    for m in p.columns:
        if m != "GK":
            K["wilcoxon_vs_GK"][m] = dict(n=int(len(p)), p=float(stats.wilcoxon(p[m], p["GK"]).pvalue))
    return K


if __name__ == "__main__":
    import analyze as A
    import gkfp as GKFP
    GKFP.N_START = int(os.environ.get("N_START", "5"))     # as in run_baselines.py
    resdir, out = sys.argv[1], sys.argv[2]
    what = sys.argv[3] if len(sys.argv) > 3 else "all"
    os.makedirs(out, exist_ok=True)
    if what in ("all", "semantic"):
        df = semantic_all(A.load_all(resdir))
        df.to_csv(os.path.join(out, "semantic.csv"), index=False)
    if what in ("all", "stability"):
        st = stability(list(data.REGISTRY.keys()))
        st.to_csv(os.path.join(out, "stability.csv"), index=False)
    if what in ("all", "stability", "summary"):
        K = stability_summary(pd.read_csv(os.path.join(out, "stability.csv")))
        json.dump(K, open(os.path.join(out, "stability_summary.json"), "w"), indent=1)
        print(json.dumps(K, indent=1))
