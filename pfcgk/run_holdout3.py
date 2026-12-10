"""Hold-out experiment with multi-start clustering (main protocol of the revised manuscript).

Identical to run_holdout2.py (same splits, grids, inputs, seeds and selection on validation accuracy), except that
GK, GKFP and SFC are run from N_START = 5 random initial partitions and the run with the best training objective
(lowest GK/GKFP objective; highest SFC log-likelihood) is kept. The choice uses training data only, so the
validated model, the tested model and the refitted model are all chosen the same way.

python run_holdout3.py OUT_DIR [data sets]
"""
import sys
import gkfp
import run_holdout2 as H2

gkfp.N_START = 5

if __name__ == "__main__":
    H2.main(sys.argv[1], sys.argv[2:] or None)
