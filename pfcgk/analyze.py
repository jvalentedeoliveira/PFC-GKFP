"""Statistics and LaTeX tables from the experiment results (Demsar, 2006).

python analyze.py RESULTS_DIR OUT_DIR
"""
import os, sys, json, pickle, glob
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data

Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def load_all(resdir):
    R = {}
    for name in data.REGISTRY:
        p = os.path.join(resdir, name + ".pkl")
        if os.path.exists(p):
            with open(p, "rb") as f:
                R[name] = pickle.load(f)
    return R


def per_run(R, variant, metric="acc", proto="test"):
    """dataset -> array over runs."""
    out = {}
    for name, res in R.items():
        vals = [run["sel"][variant][proto][metric] for run in res["runs"] if variant in run["sel"]]
        if vals:
            out[name] = np.array(vals, dtype=float)
    return out


def mean_table(R, variants, metric="acc", proto="test"):
    m = {v: {k: np.nanmean(a) for k, a in per_run(R, v, metric, proto).items()} for v in variants}
    s = {v: {k: np.nanstd(a, ddof=1) for k, a in per_run(R, v, metric, proto).items()} for v in variants}
    return pd.DataFrame(m), pd.DataFrame(s)


def avg_ranks(df, higher_better=True):
    r = (-df if higher_better else df).rank(axis=1, method="average")
    return r.mean(axis=0), r


def friedman(df, higher_better=True):
    N, k = df.shape
    Rj, _ = avg_ranks(df, higher_better)
    chi2 = 12 * N / (k * (k + 1)) * (np.sum(Rj ** 2) - k * (k + 1) ** 2 / 4)
    FF = (N - 1) * chi2 / (N * (k - 1) - chi2)
    p = 1 - stats.f.cdf(FF, k - 1, (k - 1) * (N - 1))
    cd = Q05[k] * np.sqrt(k * (k + 1) / (6 * N))
    return dict(chi2=float(chi2), FF=float(FF), df1=k - 1, df2=(k - 1) * (N - 1), p=float(p), CD=float(cd),
                ranks={c: float(v) for c, v in Rj.items()}, N=N, k=k)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[idx]))
        adj[idx] = running
    return adj


def wilcoxon_vs(df, control, others, higher_better=True, tol=1e-12):
    rows = []
    for o in others:
        d = df[control] - df[o]
        if not higher_better:
            d = -d
        w = int((d > tol).sum()); l = int((d < -tol).sum()); t = len(d) - w - l
        if np.allclose(d, 0):
            p = 1.0
        else:
            p = stats.wilcoxon(df[control], df[o], zero_method="zsplit", alternative="two-sided").pvalue
        rows.append(dict(other=o, diff=float(d.mean()), wins=w, ties=t, losses=l, p=float(p)))
    adj = holm([r["p"] for r in rows])
    for r, a in zip(rows, adj):
        r["p_holm"] = float(a)
    return rows


def fmt(x, nd=3):
    return "--" if not np.isfinite(x) else f"{x:.{nd}f}"
