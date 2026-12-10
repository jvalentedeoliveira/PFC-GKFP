"""Interpretability analyses for the CV experiment (models refitted on training + validation).

python interpret_cv.py RESULTS_CV_DIR OUT_DIR [semantic|stability|candidates]
"""
import os, sys, json
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, protocol as Pr
import run_experiment as E
import interpret as I
from gkfp import PFC, gkfp, init_partition
from models import SFC

NAMED = ["Wine", "Diabetes", "WDBC", "CTG", "Blood", "Haberman", "Liver", "Ecoli"]


def reproduce(name, run, cfg):
    """Rebuild the tested model: fitted on training + validation with the phase-1 seeds."""
    di = E.NAMES.index(name)
    X, y, names, _ = data.load(name)
    C = int(y.max()) + 1
    tr, va, te = Pr.stratified_split(y, 1000 * di + run)
    fit = np.sort(np.concatenate([tr, va]))          # as in run_cv.py
    d = cfg[1]
    Xf, Xte, feats, st = E.prep(X, y, fit, te, d)
    if cfg[0] == "PFC":
        _, d, G, lam, cov, ir, par, rs = cfg
        m = PFC(G, zeta=E.zeta_of(lam, len(fit), G), ideal=ir, par=par, cov=cov,
                seed=E.useed(di, run, G, 1) + 1000003 * rs).fit(Xf, y[fit], C)
        mu, var, active = m.v, m.var, m.active
    else:
        m = SFC(cfg[2], seed=E.useed(di, run, cfg[2], 1)).fit(Xf, y[fit], C)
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
                c, s, smax = I.semantic(rp["mu"], rp["var"], rp["Xf"])
                rows.append(dict(dataset=name, run=run["run"], method=v, d=cfg[1], rules=len(rp["mu"]),
                                 coverage=c, sim=s, sim_max=smax, acc=acc))
    return pd.DataFrame(rows)


def stability(names, d=3, lam=(0.05, 0.25, 1.0), n_init=5):
    rows = []
    from sklearn.metrics import adjusted_rand_score
    for name in names:
        di = E.NAMES.index(name)
        X, y, _, _ = data.load(name)
        C = int(y.max()) + 1
        tr, va, te = Pr.stratified_split(y, 1000 * di)
        fit = np.concatenate([tr, va])
        dd = min(d, X.shape[1])
        Xf, _, _, _ = E.prep(X, y, fit, te, dd)
        G = 2 * C
        for tag, lm in [("GK", 0.0)] + [(f"GKFP({l})", l) for l in lam]:
            parts, conds = [], []
            for s in range(n_init):
                cl = gkfp(Xf, G, zeta=E.zeta_of(lm, len(fit), G), U0=init_partition(len(fit), G, 977 * di + s))
                parts.append(np.argmax(cl["U"], 1))
                ev = np.linalg.eigvalsh(cl["F"][:, :dd, :dd])
                conds.append(np.median(np.log10(ev[:, -1] / ev[:, 0])))
            ari = [adjusted_rand_score(parts[i], parts[j]) for i in range(n_init) for j in range(i + 1, n_init)]
            rows.append(dict(dataset=name, method=tag, ari=float(np.mean(ari)), logcond=float(np.mean(conds))))
        if X.shape[1] > dd:
            for dsel in (dd, X.shape[1]):
                Xs, _, _, _ = E.prep(X, y, fit, te, dsel)
                sp = [np.sqrt(np.mean(gkfp(Xs, G, zeta=0.0, U0=init_partition(len(fit), G, 977 * di + s))["V"] ** 2))
                      for s in range(n_init)]
                rows.append(dict(dataset=name, method=f"GK-spread-d{'all' if dsel > dd else dd}", spread=float(np.mean(sp))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import analyze as A
    resdir, out = sys.argv[1], sys.argv[2]
    what = sys.argv[3] if len(sys.argv) > 3 else "all"
    os.makedirs(out, exist_ok=True)
    R = A.load_all(resdir)
    if what in ("all", "semantic"):
        df = semantic_all(R)
        df.to_csv(os.path.join(out, "semantic.csv"), index=False)
        print(df.groupby("method")[["rules", "d", "coverage", "sim", "sim_max"]].mean())
    if what in ("all", "stability"):
        st = stability(list(data.REGISTRY.keys()))
        st.to_csv(os.path.join(out, "stability.csv"), index=False)
        print(st.groupby("method")[["ari", "logcond", "spread"]].mean())
