"""Rerun of the PFC-R part of run_pfcr.py, to check how far the stored results (results/pfcr) are reproduced on
another machine.

For every split, the PFC-R grid is refitted and scored with run_pfcr.score_pfcr, and PFC-R and its ablation variants
are selected and tested with run_pfcr.variants and run_pfcr.evaluate, exactly as in run_pfcr.py. The competitors are
not refitted: their validation scores and selections are copied from STORED_DIR (they reproduce exactly, see
README). The all-data ablation (PFCR-all*) is copied under the key "stored:PFCR-all". Output in the format of
run_pfcr.py.

OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=1 python rerun_pfcr.py OUT_DIR STORED_DIR [data sets]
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
import run_experiment as E
import run_pfcr as RP

warnings.filterwarnings("ignore")


def run_dataset(name, stored_dir, part_dir):
    di = E.NAMES.index(name)
    X, y, names, n_full = data.load(name)
    C = int(y.max()) + 1
    D = X.shape[1]
    ST = pickle.load(open(os.path.join(stored_dir, name + ".pkl"), "rb"))
    V = {k: f for k, f in RP.variants(D, C).items() if k.startswith("PFCR")}
    part = os.path.join(part_dir, name + ".part.pkl")
    out = pickle.load(open(part, "rb")) if os.path.exists(part) else []      # splits already done (deterministic)
    t0 = time.time()
    for r in range(len(out), len(ST["runs"])):
        tr, va, te = Pr.stratified_split(y, 1000 * di + r)
        fitrv = np.sort(np.concatenate([tr, va]))
        old = ST["runs"][r]
        comp = [(c, a) for c, a in old["val"] if c[0] != "PFCR"]
        rows = comp + list(RP.score_pfcr(di, X, y, C, tr, va, r).items())
        sel = {k: v for k, v in old["sel"].items() if not k.startswith("PFCR")}
        for k in ("PFCR-all", "PFCR-all-nomerge"):
            if k in old["sel"]:
                sel["stored:" + k] = old["sel"][k]
        cache = {}
        for vname, pred in V.items():
            cand = [(c, a) for c, a in rows if pred(c)]
            if not cand:
                continue
            best = max(range(len(cand)), key=lambda i: (cand[i][1], -i))
            cfg, vacc = cand[best]
            if cfg not in cache:
                cache[cfg] = (RP.evaluate(di, X, y, C, tr, te, r, cfg, 0), RP.evaluate(di, X, y, C, fitrv, te, r, cfg, 1))
            sel[vname] = dict(cfg=cfg, val_acc=vacc, cv_acc=vacc, test=cache[cfg][0], refit=cache[cfg][1])
        out.append(dict(run=r, sel=sel, val=rows, n=(len(tr), len(va), len(te))))
        with open(part + ".tmp", "wb") as f:
            pickle.dump(out, f)
        os.replace(part + ".tmp", part)
        print(f"[{name}] run {r} ({time.time() - t0:.0f}s) PFCR={sel['PFCR']['test']['acc']:.3f} "
              f"(stored {old['sel']['PFCR']['test']['acc']:.3f})", flush=True)
    return dict(name=name, D=D, C=C, N=len(y), N_full=n_full, runs=out, names=names,
                protocol="hold-out, PFC-R rerun; competitors copied from " + stored_dir)


def worker(args):
    name, outdir, stored_dir = args
    part_dir = os.path.join(outdir, "partial")
    os.makedirs(part_dir, exist_ok=True)
    path = os.path.join(outdir, name + ".pkl")
    if not os.path.exists(path):
        res = run_dataset(name, stored_dir, part_dir)
        with open(path + ".tmp", "wb") as f:
            pickle.dump(res, f)
        os.replace(path + ".tmp", path)
    return name


def main(outdir, stored_dir, names=None, nproc=2):
    os.makedirs(outdir, exist_ok=True)
    names = names or E.NAMES
    cost = {}
    for n in names:
        Xn, yn, _, _ = data.load(n)
        cost[n] = len(yn) * (yn.max() + 1) * (1 + Xn.shape[1] / 10)
    names = sorted(names, key=lambda n: -cost[n])
    if nproc == 1:
        for n in names:
            print("FINISHED", worker((n, outdir, stored_dir)), flush=True)
        return
    with Pool(nproc) as p:
        for nm in p.imap_unordered(worker, [(n, outdir, stored_dir) for n in names]):
            print("FINISHED", nm, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or None, int(os.environ.get("NPROC", "2")))
