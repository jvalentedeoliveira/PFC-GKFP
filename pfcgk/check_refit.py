"""Refit every selected PFC-R model with its stored configuration and seed (as it was tested: fitted on the
training set of the split) and compare its test accuracy and size with the stored ones (results/pfcr).

On the machine that produced results/pfcr every refit is exact; on another machine some L-BFGS-B fits differ in the
last bits of floating-point arithmetic, and a few of them end in a different model (README, "Reproducibility across
machines"). The OpenBLAS kernel in use is recorded; set it with OPENBLAS_CORETYPE (e.g. SkylakeX).

OMP_NUM_THREADS=1 python check_refit.py RESULTS_DIR OUT_CSV [data sets]
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
import run_experiment as E
import interpret_pfcr as IP


def blas_kernel():
    try:
        from threadpoolctl import threadpool_info
        return ";".join(f"{i.get('internal_api')}:{i.get('architecture')}" for i in threadpool_info()
                        if i.get("user_api") == "blas")
    except Exception:
        return "unknown"


def main(res_dir, out, names=None):
    rows = []
    kern = blas_kernel()
    for name in (names or E.NAMES):
        R = pickle.load(open(os.path.join(res_dir, name + ".pkl"), "rb"))
        for run in R["runs"]:
            st = run["sel"]["PFCR"]
            rp = IP.reproduce(name, run["run"], st["cfg"])
            m = rp["model"]
            nr, nc = m.complexity()
            rows.append(dict(dataset=name, run=run["run"], cfg=str(st["cfg"]), acc_stored=st["test"]["acc"],
                             acc_refit=float(np.mean(m.predict(rp["Xte"]) == rp["y"][rp["te"]])),
                             rules_stored=st["test"]["n_rules"], rules_refit=nr,
                             cond_stored=st["test"]["n_cond"], cond_refit=nc, blas=kern))
        print(name, flush=True)
    df = pd.DataFrame(rows)
    df["same_acc"] = (df.acc_refit - df.acc_stored).abs() < 1e-9
    df["same_size"] = (df.rules_refit == df.rules_stored) & (df.cond_refit == df.cond_stored)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    df = main(sys.argv[1], sys.argv[2], sys.argv[3:] or None)
    print(f"BLAS: {df.blas.iloc[0]}")
    print(f"selected PFC-R models refitted: {len(df)}; same test accuracy: {df.same_acc.sum()}; "
          f"same size: {df.same_size.sum()}")
    print(f"mean test accuracy stored {df.acc_stored.mean():.4f}, refit {df.acc_refit.mean():.4f}")
    print("data sets with differences:", sorted(df.loc[~df.same_acc, "dataset"].unique()))
