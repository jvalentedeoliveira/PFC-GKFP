"""Competitors on Fisher-ranked inputs and the earlier two-phase designs (input to run_pfcr.py).

For each data set and each of the 10 stratified splits into training (50%), validation (25%) and test (25%) sets,
every configuration of every method below is fitted on the training set and scored by its validation accuracy; for
each variant (a method restricted to a subset of its configurations) the configuration with the best validation
accuracy (ties: first in grid order) is selected and tested (i) as fitted on the training set (the model that was
validated; main protocol) and (ii) after refitting on training + validation data (supplementary Table S5).

Methods (grids in grids.py; inputs: the d in {2,3,4,5} best attributes by Fisher score, all when D <= 5, and all D as
a reference):
  * two-phase PFCs: GK (lambda = 0) or GKFP (lambda > 0) clustering of all training data, diagonal or full
    covariance, conventional or ideal-region consequents ("PFC" = the two-phase GKFP design, "GK-conv" = the GK design
    of Ledo et al. 2017);
  * SFC (supervised fuzzy clustering), Chi-FRBCS, KNN, SVM and DT.
GK, GKFP and SFC are run from gkfp.N_START = 5 random initial partitions and keep the run with the best training
objective. run_pfcr.py copies these competitors and earlier designs into its results and adds the same competitors on
mRMR-ranked inputs.

python run_baselines.py OUT_DIR [data sets]        (about 2 h on 2 cores)
"""
import os
import sys
import time
import pickle
import warnings
from multiprocessing import Pool
import numpy as np
import data
import protocol as Pr
import gkfp
from gkfp import PFC, gkfp_ms
from models import SkWrap, SFC, ChiFRBCS
import run_experiment as E
import grids as GR

warnings.filterwarnings("ignore")
gkfp.N_START = 5
NAMES = E.NAMES


def scores_one_split(di, X, y, C, tr, va, seed_phase, D):
    """Validation accuracy on `va` of every configuration fitted on `tr`."""
    rows = {}
    ntr = len(tr)
    for d in E.d_grid(D):
        full_d = d == D and D > 5
        Xtr, Xva, _, _ = E.prep(X, y, tr, va, d)
        ytr, yva = y[tr], y[va]
        for gm in (GR.G_MULT_ALL if full_d else GR.G_MULT):
            G = gm * C
            if G > ntr // 2:
                continue
            seed = E.useed(di, seed_phase[0], G, seed_phase[1])
            for lam in (0.0,) + (GR.LAMBDAS_ALL if full_d else GR.LAMBDAS):
                try:
                    cl = gkfp_ms(Xtr, G, zeta=E.zeta_of(lam, ntr, G), seed=seed)   # gkfp.N_START starts
                except Exception:
                    continue
                for cov in (("diag",) if full_d else ("diag", "full")):
                    base = PFC(G, cov=cov, clustering=cl).fit_antecedents(Xtr)
                    la_va = base.log_activation(Xva)
                    for ir, par in GR.IRS:
                        base.ideal, base.par = ir, par
                        base.fit_consequents(Xtr, ytr, C)
                        pred = np.argmax(base.predict_proba(None, la_va), axis=1)
                        rows[("PFC", d, G, lam, cov, ir, par, 0)] = float(np.mean(pred == yva))
            try:
                m = SFC(G, seed=seed).fit(Xtr, ytr, C)
                rows[("SFC", d, G)] = float(np.mean(m.predict(Xva) == yva))
            except Exception:
                pass
        for L in GR.CHI_L:
            m = ChiFRBCS(L).fit(Xtr, ytr, C)
            rows[("Chi", d, L)] = float(np.mean(m.predict(Xva) == yva))
        for k in GR.KS:
            if k <= ntr:
                m = SkWrap("KNN", k=k).fit(Xtr, ytr, C)
                rows[("KNN", d, k)] = float(np.mean(m.predict(Xva) == yva))
        for c in GR.SVM_C:
            for g in GR.SVM_G:
                m = SkWrap("SVM", C=c, gamma=g, seed=0).fit(Xtr, ytr, C)
                rows[("SVM", d, c, g)] = float(np.mean(m.predict(Xva) == yva))
        for dep in GR.DT_DEPTH:
            for leaf in GR.DT_LEAF:
                for ccp in GR.DT_CCP:
                    m = SkWrap("DT", max_depth=dep, min_samples_leaf=leaf, ccp_alpha=ccp, seed=0).fit(Xtr, ytr, C)
                    rows[("DT", d, dep, leaf, ccp)] = float(np.mean(m.predict(Xva) == yva))
    return rows


def variants(D, C):
    """Variant name -> predicate on configuration tuples (run_experiment.variants plus fixed G and d = 4)."""
    V = E.variants(D, C)
    for k in [k for k in V if k.startswith("GKx5") or k.startswith("PFC@G=")]:
        del V[k]
    IRset = lambda c: not (c[5] == "ci" and c[6] == 1.0)
    small = lambda c: c[1] <= 5 or c[1] == D and D <= 5
    for k in GR.G_MULT:
        V[f"PFC@G={k}C"] = (lambda k: lambda c: c[0] == "PFC" and small(c) and c[2] == k * C and c[3] > 0 and c[4] == "diag" and IRset(c))(k)
        V[f"SFC@G={k}C"] = (lambda k: lambda c: c[0] == "SFC" and small(c) and c[2] == k * C)(k)
    for dd in (4,):
        dv = min(dd, D)
        for meth in ("KNN", "SVM", "DT", "SFC", "Chi"):
            V[f"{meth}@d={dd}"] = (lambda meth, dv: lambda c: c[0] == meth and c[1] == dv)(meth, dv)
        V[f"PFC@d={dd}"] = (lambda dv: lambda c: c[0] == "PFC" and c[1] == dv and c[3] > 0 and c[4] == "diag" and IRset(c))(dv)
        V[f"GK-conv@d={dd}"] = (lambda dv: lambda c: c[0] == "PFC" and c[1] == dv and c[3] == 0 and c[4] == "diag" and c[5] == "ci" and c[6] == 1.0)(dv)
    return V


def run_dataset(name):
    di = NAMES.index(name)
    X, y, names, n_full = data.load(name)
    C = int(y.max()) + 1
    D = X.shape[1]
    V = variants(D, C)
    out = []
    t0 = time.time()
    for r in range(GR.N_RUNS):
        tr, va, te = Pr.stratified_split(y, 1000 * di + r)
        scores = scores_one_split(di, X, y, C, tr, va, (r, 0), D)
        rows = list(scores.items())
        cache, sel = {}, {}
        for vname, pred in V.items():
            cand = [(c, a) for c, a in rows if pred(c)]
            if not cand:
                continue
            best = max(range(len(cand)), key=lambda i: (cand[i][1], -i))
            cfg, vacc = cand[best]
            if cfg not in cache:
                cache[cfg] = (E.evaluate(di, X, y, C, tr, te, r, cfg, 0),
                              E.evaluate(di, X, y, C, np.sort(np.concatenate([tr, va])), te, r, cfg, 1))
            sel[vname] = dict(cfg=cfg, val_acc=vacc, cv_acc=vacc, test=cache[cfg][0], refit=cache[cfg][1])
        out.append(dict(run=r, sel=sel, val=rows, n=(len(tr), len(va), len(te))))
        print(f"[{name}] run {r} ({time.time() - t0:.0f}s) PFC={sel['PFC']['test']['acc']:.3f} "
              f"SVM={sel['SVM']['test']['acc']:.3f}", flush=True)
    return dict(name=name, D=D, C=C, N=len(y), N_full=n_full, runs=out, names=names, protocol="hold-out")


def worker(args):
    name, outdir = args
    path = os.path.join(outdir, name + ".pkl")
    if not os.path.exists(path):
        res = run_dataset(name)
        with open(path + ".tmp", "wb") as f:
            pickle.dump(res, f)
        os.replace(path + ".tmp", path)
    return name


def main(outdir, names=None, nproc=None):
    os.makedirs(outdir, exist_ok=True)
    names = names or NAMES
    cost = {}
    for n in names:
        Xn, yn, _, _ = data.load(n)
        cost[n] = len(yn) * (yn.max() + 1) * (1 + Xn.shape[1] / 10)
    names = sorted(names, key=lambda n: -cost[n])
    with Pool(nproc or int(os.environ.get("NPROC", 2))) as p:
        for nm in p.imap_unordered(worker, [(n, outdir) for n in names]):
            print("FINISHED", nm, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or None)
