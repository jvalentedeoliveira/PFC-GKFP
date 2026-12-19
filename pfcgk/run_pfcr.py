"""Hold-out experiment for the refined PFC (PFC-R) and for the competitors with a choice of input selection.

Same 10 stratified 50/25/25 splits, seeds and selection rule as run_baselines.py. Every method now chooses its input
representation on the validation set among the top-d attributes by Fisher score and by mRMR (d = 2..5, or D <= 5).
Configurations of the competitors:   (name, d, params..., selector)
Configurations of PFC-R:             ("PFCR", d, Gc, lam, rho, finetune, merge, selector)
  Gc   rules per class (1, 2, 3);  lam  focal-point weight (zeta = lam * n_c / Gc; 0 = GK);
  rho  L1 penalty on inverse widths (0.02, 0.01, 0.005 or 0); finetune 1/0 (joint fine-tuning or only rule weights and
  consequents); merge 1/0 (merging of similar membership functions).
Fisher-input results of the competitors are taken from run_baselines.py (same seeds, five-start clustering) and
their mRMR-input configurations are scored here.

python run_pfcr.py OUT_DIR BASELINES_DIR [data sets]
"""
import os
import sys
import copy
import time
import pickle
import warnings
from multiprocessing import Pool
import numpy as np
import data
import protocol as Pr
import gkfp
import run_experiment as E
import grids as GR
from pfcr import PFCR

warnings.filterwarnings("ignore")
gkfp.N_START = 5
NAMES = E.NAMES
GCS = (1, 2, 3)
LAMS = (0.0, 0.1)
RHOS = (0.02, 0.01, 0.005, 0.0)        # final grid; the first run used (0.02, 0.0), see patch_rho.py
SELECTORS = ("fisher", "mrmr")
ALL_GCS = (1, 2)          # coarse grid with all attributes (D > 5, reference only)


def pfcr_seed(di, r, Gc, phase):
    return E.useed(di, r, 100 + Gc, phase)


def _fit_variants(Xtr, ytr, C, Gc, lam, rho, finetune, seed):
    """Fit once and return {merge: model} for merge = 0 and 1."""
    m0 = PFCR(Gc=Gc, zeta_rel=lam, rho=rho, finetune=bool(finetune), merge=False, seed=seed).fit(Xtr, ytr, C)
    m1 = copy.deepcopy(m0).simplify(Xtr, np.eye(C)[ytr])
    return {0: m0, 1: m1}


def pfcr_configs(D):
    small_d = [d for d in E.d_grid(D) if d <= 5 or (d == D and D <= 5)]
    out = []
    for sel in SELECTORS:
        for d in small_d:
            for Gc in GCS:
                for lam in LAMS:
                    for rho in RHOS:
                        out.append(("PFCR", d, Gc, lam, rho, 1, sel))
                    out.append(("PFCR", d, Gc, lam, 0.0, 0, sel))
    if D > 5:
        for Gc in ALL_GCS:
            out.append(("PFCR", D, Gc, 0.1, 0.02, 1, "fisher"))
    return out


def score_pfcr(di, X, y, C, tr, va, r, safeguarded=None):
    """Validation accuracy of every PFC-R configuration; the fine-tuned fits redone by the safeguard are appended to
    `safeguarded` (one entry per fit, without the merge flag)."""
    rows = {}
    D = X.shape[1]
    cache = {}
    for base in pfcr_configs(D):
        _, d, Gc, lam, rho, ft, sel = base
        E.SELECTOR = sel
        key = (sel, d)
        if key not in cache:
            cache[key] = E.prep(X, y, tr, va, d)
        Xtr, Xva, _, _ = cache[key]
        try:
            ms = _fit_variants(Xtr, y[tr], C, Gc, lam, rho, ft, pfcr_seed(di, r, Gc, 0))
        except Exception:
            continue
        if safeguarded is not None and ms[0].safeguarded:
            safeguarded.append(base)
        for mg, mdl in ms.items():
            rows[("PFCR", d, Gc, lam, rho, ft, mg, sel)] = float(np.mean(mdl.predict(Xva) == y[va]))
    E.SELECTOR = "fisher"
    return rows


def score_competitors_mrmr(di, X, y, C, tr, va, r):
    """Competitor configurations on mRMR inputs (validation accuracy), same grids as run_baselines.scores_one_split."""
    from models import SkWrap, SFC, ChiFRBCS
    rows = {}
    E.SELECTOR = "mrmr"
    D = X.shape[1]
    ntr = len(tr)
    for d in [d for d in E.d_grid(D) if d <= 5 or (d == D and D <= 5)]:
        Xtr, Xva, _, _ = E.prep(X, y, tr, va, d)
        ytr, yva = y[tr], y[va]
        for gm in GR.G_MULT:
            G = gm * C
            if G > ntr // 2:
                continue
            try:
                m = SFC(G, seed=E.useed(di, r, G, 0)).fit(Xtr, ytr, C)
                rows[("SFC", d, G, "mrmr")] = float(np.mean(m.predict(Xva) == yva))
            except Exception:
                pass
        for L in GR.CHI_L:
            rows[("Chi", d, L, "mrmr")] = float(np.mean(ChiFRBCS(L).fit(Xtr, ytr, C).predict(Xva) == yva))
        for k in GR.KS:
            if k <= ntr:
                rows[("KNN", d, k, "mrmr")] = float(np.mean(SkWrap("KNN", k=k).fit(Xtr, ytr, C).predict(Xva) == yva))
        for c in GR.SVM_C:
            for g in GR.SVM_G:
                m = SkWrap("SVM", C=c, gamma=g, seed=0).fit(Xtr, ytr, C)
                rows[("SVM", d, c, g, "mrmr")] = float(np.mean(m.predict(Xva) == yva))
        for dep in GR.DT_DEPTH:
            for leaf in GR.DT_LEAF:
                for ccp in GR.DT_CCP:
                    m = SkWrap("DT", max_depth=dep, min_samples_leaf=leaf, ccp_alpha=ccp, seed=0).fit(Xtr, ytr, C)
                    rows[("DT", d, dep, leaf, ccp, "mrmr")] = float(np.mean(m.predict(Xva) == yva))
    E.SELECTOR = "fisher"
    return rows


def laplace_dt_metrics(m, Xte, yte, C):
    """Test metrics of a fitted tree with Laplace-smoothed leaf frequencies."""
    t = m.m.tree_
    val = t.value[:, 0, :]
    cnt = val / val.sum(1, keepdims=True) * t.n_node_samples[:, None]
    full = np.zeros((t.node_count, C))
    full[:, m.m.classes_] = cnt
    c = full[m.m.apply(Xte)]
    p = (c + 1.0) / (c.sum(1, keepdims=True) + C)
    return Pr.metrics(yte, p, np.argmax(p, 1), C)


def evaluate(di, X, y, C, fit, te, r, cfg, phase):
    if cfg[0] == "PFCR":
        _, d, Gc, lam, rho, ft, mg, sel = cfg
        E.SELECTOR = sel
        Xf, Xte, feats, st = E.prep(X, y, fit, te, d)
        E.SELECTOR = "fisher"
        mdl = _fit_variants(Xf, y[fit], C, Gc, lam, rho, ft, pfcr_seed(di, r, Gc, phase))[mg]
        proba = mdl.predict_proba(Xte)
        res = Pr.metrics(y[te], proba, np.argmax(proba, 1), C)
        nr, nc = mdl.complexity()
        res.update(n_rules=nr, n_cond=nc, feats=tuple(int(f) for f in feats), n_sets=float(np.mean(mdl.n_sets())),
                   n_merged=int(mdl.n_merged), safeguarded=bool(getattr(mdl, "safeguarded", False)))
        return res
    sel = "mrmr" if cfg[-1] == "mrmr" else "fisher"
    base = cfg[:-1] if sel == "mrmr" else cfg
    E.SELECTOR = sel
    res = E.evaluate(di, X, y, C, fit, te, r, base, phase)
    if base[0] == "DT":
        Xf, Xte, _, _ = E.prep(X, y, fit, te, base[1])
        m = E.make_model(base, C, r).fit(Xf, y[fit], C)
        res["laplace"] = laplace_dt_metrics(m, Xte, y[te], C)
    E.SELECTOR = "fisher"
    return res


def variants(D, C):
    small = lambda c: c[1] <= 5 or c[1] == D and D <= 5
    P = lambda c: c[0] == "PFCR" and small(c)
    V = {
        "PFCR":        lambda c: P(c) and c[5] == 1 and c[6] == 1,
        "PFCR-nomerge": lambda c: P(c) and c[5] == 1 and c[6] == 0,
        "PFCR-noft":   lambda c: P(c) and c[5] == 0 and c[6] == 1,
        "PFCR-rho0":   lambda c: P(c) and c[5] == 1 and c[6] == 1 and c[4] == 0,
        "PFCR-GK":     lambda c: P(c) and c[5] == 1 and c[6] == 1 and c[3] == 0,
        "PFCR-fisher": lambda c: P(c) and c[5] == 1 and c[6] == 1 and c[7] == "fisher",
    }
    for meth in ("SFC", "Chi", "KNN", "SVM", "DT"):
        V[meth] = (lambda meth: lambda c: c[0] == meth and small(c))(meth)
        V[meth + "-fisher"] = (lambda meth: lambda c: c[0] == meth and small(c) and c[-1] != "mrmr")(meth)
    V["DT-d2"] = lambda c: c[0] == "DT" and small(c) and c[2] is not None and c[2] <= 2
    V["DT-d3"] = lambda c: c[0] == "DT" and small(c) and c[2] is not None and c[2] <= 3
    for dd in (2, 3, 4, 5):
        dv = min(dd, D)
        for meth in ("KNN", "SVM", "DT", "SFC", "Chi"):
            V[f"{meth}@d={dd}"] = (lambda meth, dv: lambda c: c[0] == meth and c[1] == dv)(meth, dv)
        V[f"PFCR@d={dd}"] = (lambda dv: lambda c: c[0] == "PFCR" and c[1] == dv and c[5] == 1 and c[6] == 1)(dv)
    if D > 5:
        V["PFCR@d=all"] = lambda c: c[0] == "PFCR" and c[1] == D
    for k in GCS:
        V[f"PFCR@Gc={k}"] = (lambda k: lambda c: P(c) and c[2] == k and c[5] == 1 and c[6] == 1)(k)
    return V


def run_dataset(name, h3dir):
    di = NAMES.index(name)
    X, y, names, n_full = data.load(name)
    C = int(y.max()) + 1
    D = X.shape[1]
    H3 = pickle.load(open(os.path.join(h3dir, name + ".pkl"), "rb"))
    V = variants(D, C)
    out = []
    part = os.path.join(PART_DIR, name + ".part.pkl") if PART_DIR else None
    if part and os.path.exists(part):
        out = pickle.load(open(part, "rb"))          # runs already finished (each run is deterministic)
    t0 = time.time()
    for r in range(len(out), GR.N_RUNS):
        tr, va, te = Pr.stratified_split(y, 1000 * di + r)
        fitrv = np.sort(np.concatenate([tr, va]))
        prev = dict(H3["runs"][r]["val"])
        rows = {c: a for c, a in prev.items() if c[0] in ("SFC", "Chi", "KNN", "SVM", "DT")}   # Fisher inputs
        rows.update(score_competitors_mrmr(di, X, y, C, tr, va, r))
        sg = []
        rows.update(score_pfcr(di, X, y, C, tr, va, r, safeguarded=sg))
        rows = list(rows.items())
        cache, sel = {}, {}
        for vname, pred in V.items():
            cand = [(c, a) for c, a in rows if pred(c)]
            if not cand:
                continue
            best = max(range(len(cand)), key=lambda i: (cand[i][1], -i))
            cfg, vacc = cand[best]
            if cfg not in cache:
                cache[cfg] = (evaluate(di, X, y, C, tr, te, r, cfg, 0), evaluate(di, X, y, C, fitrv, te, r, cfg, 1))
            sel[vname] = dict(cfg=cfg, val_acc=vacc, cv_acc=vacc, test=cache[cfg][0], refit=cache[cfg][1])
        # previous design (two-phase PFC, Fisher inputs) and its GK variant, from run_baselines.py
        for v in ("PFC", "GK-conv", "SVM@d=all", "KNN@d=all", "DT@d=all", "SFC@d=all", "Chi@d=all"):
            if v in H3["runs"][r]["sel"]:
                sel["old:" + v] = H3["runs"][r]["sel"][v]
        out.append(dict(run=r, sel=sel, val=rows, n=(len(tr), len(va), len(te)), safeguarded_val=sg))
        if part:
            with open(part + ".tmp", "wb") as f:
                pickle.dump(out, f)
            os.replace(part + ".tmp", part)
        print(f"[{name}] run {r} ({time.time() - t0:.0f}s) PFCR={sel['PFCR']['test']['acc']:.3f} "
              f"oldPFC={sel['old:PFC']['test']['acc']:.3f} SVM={sel['SVM']['test']['acc']:.3f}", flush=True)
    return dict(name=name, D=D, C=C, N=len(y), N_full=n_full, runs=out, names=names, protocol="hold-out, PFC-R")


PART_DIR = None


def worker(args):
    global PART_DIR
    name, outdir, h3dir = args
    PART_DIR = os.path.join(outdir, "partial")
    os.makedirs(PART_DIR, exist_ok=True)
    path = os.path.join(outdir, name + ".pkl")
    if not os.path.exists(path):
        res = run_dataset(name, h3dir)
        with open(path + ".tmp", "wb") as f:
            pickle.dump(res, f)
        os.replace(path + ".tmp", path)
    return name


def main(outdir, h3dir, names=None, nproc=2):
    os.makedirs(outdir, exist_ok=True)
    names = names or NAMES
    cost = {}
    for n in names:
        Xn, yn, _, _ = data.load(n)
        cost[n] = len(yn) * (yn.max() + 1) * (1 + Xn.shape[1] / 10)
    names = sorted(names, key=lambda n: -cost[n])
    with Pool(nproc) as p:
        for nm in p.imap_unordered(worker, [(n, outdir, h3dir) for n in names]):
            print("FINISHED", nm, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or None)
