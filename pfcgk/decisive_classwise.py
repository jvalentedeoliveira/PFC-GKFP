"""Decisiveness of the selected class-wise PFC-R models (phase 0, test as fitted), for comparison with the
all-data initialization ablation (run_pfcr_all.py records it for its own models).

Each selected model is refitted exactly as in run_pfcr.evaluate (same inputs, seed and configuration); the test accuracy
of the refitted model is checked against the stored one.

python decisive_classwise.py RESULTS_DIR OUT_CSV
"""
import os
import sys
import pickle
import warnings
from multiprocessing import Pool
import numpy as np
import data
import protocol as Pr
import run_pfcr as RP
from run_pfcr_all import decisiveness

warnings.filterwarnings("ignore")
E = RP.E


def one(args):
    resdir, fname = args
    res = pickle.load(open(os.path.join(resdir, fname), "rb"))
    name = res["name"]
    di = RP.NAMES.index(name)
    X, y, _, _ = data.load(name)
    C = int(y.max()) + 1
    rows = []
    for run in res["runs"]:
        r = run["run"]
        s = run["sel"]["PFCR"]
        _, d, Gc, lam, rho, ft, mg, sel = s["cfg"]
        tr, va, te = Pr.stratified_split(y, 1000 * di + r)
        E.SELECTOR = sel
        Xf, Xte, _, _ = E.prep(X, y, tr, te, d)
        E.SELECTOR = "fisher"
        m = RP._fit_variants(Xf, y[tr], C, Gc, lam, rho, ft, RP.pfcr_seed(di, r, Gc, 0))[mg]
        acc = float(np.mean(m.predict(Xte) == y[te]))
        rows.append(dict(name=name, run=r, C=C, decisive=decisiveness(m, Xf), acc=acc,
                         acc_stored=float(s["test"]["acc"])))
    return rows


def main(resdir, out_csv, nproc=2):
    import pandas as pd
    files = sorted(f for f in os.listdir(resdir) if f.endswith(".pkl"))
    with Pool(nproc) as p:
        rows = [r for part in p.imap_unordered(one, [(resdir, f) for f in files]) for r in part]
    df = pd.DataFrame(rows).sort_values(["name", "run"])
    df.to_csv(out_csv, index=False)
    bad = df[np.abs(df.acc - df.acc_stored) > 1e-12]
    print("reproduced", len(df), "models; mismatched test accuracy:", len(bad))
    return df


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
