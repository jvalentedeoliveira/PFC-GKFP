"""Load the PFC-R results (run_pfcr.py) and add the FIGS selections (run_figs.py) to every run.

Both result sets use the same data sets, splits and seeds; the runs are matched by index and checked by their sizes.
"""
import os
import pickle
import analyze as A

_ORIG = A.load_all
FIGS_DIR = "../results/figs"


def load_merged(resdir, figsdir=None):
    figsdir = figsdir or FIGS_DIR
    R = _ORIG(resdir)
    for name, res in R.items():
        F = pickle.load(open(os.path.join(figsdir, name + ".pkl"), "rb"))
        assert len(F["runs"]) == len(res["runs"]), name
        for run, fr in zip(res["runs"], F["runs"]):
            assert tuple(run["n"]) == tuple(fr["n"]), (name, run["run"])
            run["sel"].update(fr["sel"])
    return R


def patch_loader(figsdir=None):
    """Make analyze.load_all return the merged results, for scripts that call it directly."""
    A.load_all = lambda resdir: load_merged(resdir, figsdir)
