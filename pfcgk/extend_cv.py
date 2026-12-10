"""Add configurations to the CV grids of KNN, SVM and Chi-FRBCS (same folds), re-select and re-test.

python extend_cv.py RESULTS_CV_DIR dataset [dataset ...]
The new values extend the grids at their upper ends, so they are placed after the existing
values of the same method and number of attributes (grid order for ties is preserved).
"""
import os, sys, pickle, warnings, time
import numpy as np
from collections import defaultdict
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, protocol as Pr
import run_experiment as E
import run_cv as CV
from models import SkWrap, ChiFRBCS
warnings.filterwarnings("ignore")

EXTRA_K = (45, 61)
EXTRA_C = ()
EXTRA_L = (9, 11)


def extra_scores(X, y, C, tr, va, D):
    rows = {}
    for d in E.d_grid(D):
        Xtr, Xva, _, _ = E.prep(X, y, tr, va, d)
        ytr, yva = y[tr], y[va]
        for L in EXTRA_L:
            rows[("Chi", d, L)] = float(np.mean(ChiFRBCS(L).fit(Xtr, ytr, C).predict(Xva) == yva))
        for k in EXTRA_K:
            if k <= len(tr):
                rows[("KNN", d, k)] = float(np.mean(SkWrap("KNN", k=k).fit(Xtr, ytr, C).predict(Xva) == yva))
        for c in EXTRA_C:
            for g in CV.SVM_G:
                rows[("SVM", d, c, g)] = float(np.mean(SkWrap("SVM", C=c, gamma=g, seed=0).fit(Xtr, ytr, C).predict(Xva) == yva))
    return rows


def extend(name, resdir):
    path = os.path.join(resdir, name + ".pkl")
    res = pickle.load(open(path, "rb"))
    if res.get("extended"):
        return name
    di = CV.NAMES.index(name)
    X, y, _, _ = data.load(name)
    C, D = res["C"], res["D"]
    V = CV.variants(D, C)
    t0 = time.time()
    for run in res["runs"]:
        r = run["run"]
        tr, va, te = Pr.stratified_split(y, 1000 * di + r)
        fit = np.sort(np.concatenate([tr, va]))
        fold = CV.stratified_folds(y[fit], CV.K_FOLDS, 7 * di + 101 * r + 5)
        acc = defaultdict(list)
        for k in range(CV.K_FOLDS):
            for cfg, a in extra_scores(X, y, C, fit[fold != k], fit[fold == k], D).items():
                acc[cfg].append(a)
        # order: new configurations right after the last existing one of the same (method, d)
        idx = {}
        for i, (cfg, _) in enumerate(run["cv"]):
            idx[(cfg[0], cfg[1])] = i
        cv = [(cfg, a, float(i)) for i, (cfg, a) in enumerate(run["cv"])]
        for j, (cfg, a) in enumerate(acc.items()):
            if len(a) == CV.K_FOLDS:
                cv.append((cfg, float(np.mean(a)), idx[(cfg[0], cfg[1])] + 0.001 * (j + 1)))
        cv.sort(key=lambda t: t[2])
        run["cv"] = [(c, a) for c, a, _ in cv]
        cache = {s["cfg"]: s["test"] for s in run["sel"].values()}
        sel = {}
        for vname, pred in V.items():
            cand = [(c, a) for c, a in run["cv"] if pred(c)]
            if not cand:
                continue
            best = max(range(len(cand)), key=lambda i: (cand[i][1], -i))
            cfg, cvacc = cand[best]
            if cfg not in cache:
                cache[cfg] = CV.evaluate(di, X, y, C, fit, te, r, cfg)
            sel[vname] = dict(cfg=cfg, cv_acc=cvacc, test=cache[cfg])
        run["sel"] = sel
    res["extended"] = dict(K=EXTRA_K, C=EXTRA_C, L=EXTRA_L)
    with open(path + ".tmp", "wb") as f:
        pickle.dump(res, f)
    os.replace(path + ".tmp", path)
    print(f"extended {name} ({time.time() - t0:.0f}s)", flush=True)
    return name


if __name__ == "__main__":
    resdir = sys.argv[1]
    names = sys.argv[2:]
    with Pool(int(os.environ.get("NPROC", 1))) as p:
        for nm in p.imap_unordered(lambda_ := None or __import__("functools").partial(extend, resdir=resdir), names):
            pass
