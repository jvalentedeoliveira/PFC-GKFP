"""Model selection by validation accuracy, log-loss or Brier score (supplementary Section S5).

The stored results keep only the validation accuracy of each configuration, so selecting by another criterion needs
every configuration to be fitted again. This script fits, on the same splits and with the same grids, inputs and seeds
as run_baselines.py, run_pfcr.py and run_figs.py, every configuration of

  PFC-R (main grid: joint fine-tuning, merging, d <= 5, both rankings), SFC, Chi-FRBCS, KNN, SVM, DT and FIGS,

and records, for each, its validation accuracy, log-loss and Brier score and its test accuracy, log-loss, Brier score,
ECE and size, the tested model being the one the original scripts test (run_experiment.evaluate, run_pfcr.evaluate,
run_figs.evaluate; phase 0, fitted on the training set). Validation metrics come from the model that the original
scripts validate: for DT the tree with random_state 0 (the original selection), for the SVM the plain SVC's
predictions for accuracy and the Platt-scaled probabilities of run_experiment.evaluate (CalibratedClassifierCV on the
training set) for log-loss and Brier score. DT(depth <= 3) is evaluated with leaf frequencies and with Laplace-smoothed
leaf frequencies, each selected on its own validation probabilities.

Output: OUT_DIR/<data set>.pkl with, per split, the rows (cfg, val metrics, test metrics) in the order of the stored
validation lists (so that ties go to the same configuration as in the paper), and a per-split partial file.

OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=1 python run_select_criteria.py OUT_DIR PFCR_DIR FIGS_DIR [data sets]
"""
import os
import sys
import time
import pickle
import warnings
from multiprocessing import Pool
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC
import data
import protocol as Pr
import gkfp
import run_experiment as E
import grids as GR
import run_pfcr as RP
import run_figs as RF

warnings.filterwarnings("ignore")
gkfp.N_START = 5
VAL_KEYS = ("acc", "nll", "brier")
TEST_KEYS = ("acc", "nll", "brier", "ece")


def _m(y, proba, pred, C, keys):
    r = Pr.metrics(y, proba, pred, C)
    return {k: r[k] for k in keys}


def _small_ds(D):
    return [d for d in E.d_grid(D) if d <= 5 or (d == D and D <= 5)]


def competitors(di, X, y, C, tr, va, te, r, sel):
    """Every competitor configuration on inputs ranked by `sel`; keys as in the stored results."""
    from models import SkWrap, SFC, ChiFRBCS
    rows = []
    D = X.shape[1]
    ntr = len(tr)
    suf = ("mrmr",) if sel == "mrmr" else ()
    E.SELECTOR = sel
    for d in _small_ds(D):
        Xtr, Xvt, _, _ = E.prep(X, y, tr, np.concatenate([va, te]), d)
        Xva, Xte = Xvt[:len(va)], Xvt[len(va):]
        ytr, yva, yte = y[tr], y[va], y[te]

        def add(cfg, mv, mt, size):
            pv, pt = mv.predict_proba(Xva), mt.predict_proba(Xte)
            val = _m(yva, pv, mv.predict(Xva), C, VAL_KEYS)
            test = _m(yte, pt, mt.predict(Xte), C, TEST_KEYS)
            test.update(n_rules=size[0], n_cond=size[1])
            rows.append((cfg + suf, val, test))

        for gm in GR.G_MULT:
            G = gm * C
            if G > ntr // 2:
                continue
            try:
                m = SFC(G, seed=E.useed(di, r, G, 0)).fit(Xtr, ytr, C)
            except Exception:
                continue
            add(("SFC", d, G), m, m, m.complexity())
        for L in GR.CHI_L:
            m = ChiFRBCS(L).fit(Xtr, ytr, C)
            add(("Chi", d, L), m, m, m.complexity())
        for k in GR.KS:
            if k <= ntr:
                m = SkWrap("KNN", k=k).fit(Xtr, ytr, C)
                add(("KNN", d, k), m, m, m.complexity())
        ncv = min(5, int(np.bincount(ytr)[np.unique(ytr)].min()))
        for c in GR.SVM_C:
            for g in GR.SVM_G:
                m = SkWrap("SVM", C=c, gamma=g, seed=0).fit(Xtr, ytr, C)
                pv_pred, pt_pred = m.predict(Xva), m.predict(Xte)
                pv, pt = np.zeros((len(va), C)), np.zeros((len(te), C))
                if ncv >= 2:      # as run_experiment.evaluate
                    cal = CalibratedClassifierCV(SVC(C=c, gamma=g / d, kernel="rbf", random_state=r),
                                                 method="sigmoid", cv=ncv, ensemble=False).fit(Xtr, ytr)
                    pv[:, cal.classes_] = cal.predict_proba(Xva)
                    pt[:, cal.classes_] = cal.predict_proba(Xte)
                else:
                    pv[np.arange(len(va)), pv_pred] = 1.0
                    pt[np.arange(len(te)), pt_pred] = 1.0
                test = _m(yte, pt, pt_pred, C, TEST_KEYS)
                test.update(n_rules=None, n_cond=None)
                rows.append((("SVM", d, c, g) + suf, _m(yva, pv, pv_pred, C, VAL_KEYS), test))
        for dep in GR.DT_DEPTH:
            for leaf in GR.DT_LEAF:
                for ccp in GR.DT_CCP:
                    cfg = ("DT", d, dep, leaf, ccp)
                    mv = SkWrap("DT", max_depth=dep, min_samples_leaf=leaf, ccp_alpha=ccp, seed=0).fit(Xtr, ytr, C)
                    mt = E.make_model(cfg, C, r).fit(Xtr, ytr, C)            # the tested tree (seed r)
                    pv, pt = mv.predict_proba(Xva), mt.predict_proba(Xte)
                    val = _m(yva, pv, mv.predict(Xva), C, VAL_KEYS)
                    test = _m(yte, pt, mt.predict(Xte), C, TEST_KEYS)
                    nr, nc = mt.complexity()
                    test.update(n_rules=nr, n_cond=nc)
                    lv = RP.laplace_dt_metrics(mv, Xva, yva, C)
                    lt = RP.laplace_dt_metrics(mt, Xte, yte, C)
                    val["laplace"] = {k: lv[k] for k in VAL_KEYS}
                    test["laplace"] = {k: lt[k] for k in TEST_KEYS}
                    rows.append((cfg + suf, val, test))
    E.SELECTOR = "fisher"
    return rows


def pfcr_rows(di, X, y, C, tr, va, te, r):
    rows = []
    D = X.shape[1]
    cache = {}
    for base in RP.pfcr_configs(D):
        _, d, Gc, lam, rho, ft, sel = base
        if ft != 1 or not (d <= 5 or (d == D and D <= 5)):
            continue
        E.SELECTOR = sel
        if (sel, d) not in cache:
            Xtr, Xvt, _, _ = E.prep(X, y, tr, np.concatenate([va, te]), d)
            cache[(sel, d)] = (Xtr, Xvt[:len(va)], Xvt[len(va):])
        E.SELECTOR = "fisher"
        Xtr, Xva, Xte = cache[(sel, d)]
        try:
            m = RP._fit_variants(Xtr, y[tr], C, Gc, lam, rho, ft, RP.pfcr_seed(di, r, Gc, 0))[1]
        except Exception:
            continue
        pv, pt = m.predict_proba(Xva), m.predict_proba(Xte)
        val = _m(y[va], pv, m.predict(Xva), C, VAL_KEYS)
        test = _m(y[te], pt, np.argmax(pt, 1), C, TEST_KEYS)          # as run_pfcr.evaluate
        nr, nc = m.complexity()
        test.update(n_rules=nr, n_cond=nc, safeguarded=bool(getattr(m, "safeguarded", False)))
        rows.append((("PFCR", d, Gc, lam, rho, ft, 1, sel), val, test))
    return rows


def figs_rows(di, X, y, C, tr, va, te, r):
    rows = []
    D = X.shape[1]
    o_tr = {s: RF.order_of(X, y, tr, s) for s in RF.SELECTORS}
    for cfg in RF.configs(D):
        _, d, k, sel = cfg
        if sel == "all":
            continue
        o = o_tr[sel]
        Xtr, Xvt, _ = RF.prep(X, tr, np.concatenate([va, te]), o, d)
        Xva, Xte = Xvt[:len(va)], Xvt[len(va):]
        m = RF.fit(k, r, di, Xtr, y[tr])
        pred_v = np.argmax(RF.full_proba(m, Xva, C), 1)                 # as run_figs (softmax argmax)
        pred_t = np.argmax(RF.full_proba(m, Xte, C), 1)
        val = _m(y[va], RF.full_proba(m, Xva, C, clipped=True), pred_v, C, VAL_KEYS)
        test = _m(y[te], RF.full_proba(m, Xte, C, clipped=True), pred_t, C, TEST_KEYS)
        nl, nc = RF.size(m)
        test.update(n_rules=nl, n_cond=nc)
        rows.append((cfg, val, test))
    return rows


def ordered(rows, stored_order):
    pos = {c: i for i, c in enumerate(stored_order)}
    missing = [c for c, _, _ in rows if c not in pos]
    assert not missing, ("configuration not in the stored results", missing[:3])
    return sorted(rows, key=lambda t: pos[t[0]])


def run_dataset(name, pfcr_dir, figs_dir, part_dir):
    di = E.NAMES.index(name)
    X, y, names, n_full = data.load(name)
    C = int(y.max()) + 1
    ST = pickle.load(open(os.path.join(pfcr_dir, name + ".pkl"), "rb"))
    SF = pickle.load(open(os.path.join(figs_dir, name + ".pkl"), "rb"))
    part = os.path.join(part_dir, name + ".part.pkl")
    out = pickle.load(open(part, "rb")) if os.path.exists(part) else []
    t0 = time.time()
    for r in range(len(out), len(ST["runs"])):
        tr, va, te = Pr.stratified_split(y, 1000 * di + r)
        rows = competitors(di, X, y, C, tr, va, te, r, "fisher") + competitors(di, X, y, C, tr, va, te, r, "mrmr")
        rows += pfcr_rows(di, X, y, C, tr, va, te, r)
        order = [c for c, _ in ST["runs"][r]["val"]]
        rows = ordered(rows, order)
        frows = ordered(figs_rows(di, X, y, C, tr, va, te, r), [c for c, _ in SF["runs"][r]["val"]])
        out.append(dict(run=r, rows=rows + frows, n=(len(tr), len(va), len(te))))
        with open(part + ".tmp", "wb") as f:
            pickle.dump(out, f)
        os.replace(part + ".tmp", part)
        print(f"[{name}] run {r} ({time.time() - t0:.0f}s) {len(rows) + len(frows)} configurations", flush=True)
    return dict(name=name, D=X.shape[1], C=C, N=len(y), runs=out)


def worker(args):
    name, outdir, pfcr_dir, figs_dir = args
    part_dir = os.path.join(outdir, "partial")
    os.makedirs(part_dir, exist_ok=True)
    path = os.path.join(outdir, name + ".pkl")
    if not os.path.exists(path):
        res = run_dataset(name, pfcr_dir, figs_dir, part_dir)
        with open(path + ".tmp", "wb") as f:
            pickle.dump(res, f)
        os.replace(path + ".tmp", path)
    return name


def main(outdir, pfcr_dir, figs_dir, names=None, nproc=2):
    os.makedirs(outdir, exist_ok=True)
    names = names or E.NAMES
    cost = {}
    for n in names:
        Xn, yn, _, _ = data.load(n)
        cost[n] = len(yn) * (yn.max() + 1) * (1 + Xn.shape[1] / 10)
    names = sorted(names, key=lambda n: -cost[n])
    if nproc == 1:
        for n in names:
            print("FINISHED", worker((n, outdir, pfcr_dir, figs_dir)), flush=True)
        return
    with Pool(nproc) as p:
        for nm in p.imap_unordered(worker, [(n, outdir, pfcr_dir, figs_dir) for n in names]):
            print("FINISHED", nm, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:] or None, int(os.environ.get("NPROC", "2")))
