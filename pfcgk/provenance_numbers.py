"""Numbers of Section 5.1 that come from the two earlier runs of PFC-R kept in results/provenance/.

  * first run, before the safeguard of Section 3.4 existed (pfcr_before_safeguard): change of PFC-R's mean test
    accuracy when the selected configuration is refitted on training + validation data ("PFC-R lost 2.2 points in the
    first run");
  * second run, with rho in {0, 0.02} (pfcr_rho02), against the final grid rho in {0, 0.005, 0.01, 0.02}
    (results/pfcr): mean test accuracy and number of conditions of PFC-R ("improved by 0.3 points and 2.5
    conditions").

How results/pfcr was produced from these runs (patch_safeguard.py, patch_rho.py) is described in REPRODUCIBILITY.md.

python provenance_numbers.py ../results/provenance ../results/pfcr
"""
import os
import sys
import json
import numpy as np
import analyze as A


def mean_of(R, metric, proto="test"):
    return float(A.mean_table(R, ["PFCR"], metric, proto)[0]["PFCR"].mean())


def main(prov, final):
    R0 = A.load_all(os.path.join(prov, "pfcr_before_safeguard"))
    R1 = A.load_all(os.path.join(prov, "pfcr_rho02"))
    R2 = A.load_all(final)
    K = dict(first_run=dict(test_acc=mean_of(R0, "acc"), refit_acc=mean_of(R0, "acc", "refit")),
             second_run=dict(acc=mean_of(R1, "acc"), n_cond=mean_of(R1, "n_cond")),
             final=dict(acc=mean_of(R2, "acc"), n_cond=mean_of(R2, "n_cond"), refit_acc=mean_of(R2, "acc", "refit")))
    K["first_run"]["refit_change_points"] = 100 * (K["first_run"]["refit_acc"] - K["first_run"]["test_acc"])
    K["final"]["refit_change_points"] = 100 * (K["final"]["refit_acc"] - K["final"]["acc"])
    K["finer_rho_grid"] = dict(acc_gain_points=100 * (K["final"]["acc"] - K["second_run"]["acc"]),
                               conditions_removed=K["second_run"]["n_cond"] - K["final"]["n_cond"])
    return K


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1], sys.argv[2]), indent=1))
