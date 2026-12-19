"""Hyperparameter grids shared by the experiments (run_baselines.py, run_pfcr.py, run_select_criteria.py).

Every method is fitted with every configuration of its grid on the training set and selected on the validation set.
The grids of PFC-R itself (G_c, lambda, rho, rankings) are in run_pfcr.py.
"""
import os

N_RUNS = int(os.environ.get("N_RUNS", 10))     # stratified 50/25/25 splits per data set

# two-phase PFCs (earlier designs): GK / GKFP clustering, zeta = lambda * n_fit / G
LAMBDAS = (0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0)
LAMBDAS_ALL = (0.02, 0.1, 0.5)                  # coarser grid when d = D > 5 (reference variants only)
G_MULT = (1, 2, 3, 4)                           # G = G_MULT * C rules (two-phase PFCs and SFC)
G_MULT_ALL = (1, 2)
ALPHAS = (0.05, 0.1, 0.3, 0.5, 0.7, 0.9)        # ideal-region consequents: alpha-cut levels
PCIS = (1.5, 2.0, 3.0, 4.0, 6.0)                # ideal-region consequents: contrast-intensification powers
IRS = [("ci", 1.0)] + [("alpha", a) for a in ALPHAS] + [("ci", p) for p in PCIS]   # ("ci", 1.0) = conventional

# competitors
KS = (1, 3, 5, 7, 9, 11, 15, 21, 31, 45, 61)    # KNN
SVM_C = (0.01, 0.1, 1, 10, 100, 1000)           # SVM, RBF kernel, gamma = SVM_G / d
SVM_G = (0.01, 0.1, 1, 10, 100)
DT_DEPTH = (1, 2, 3, 4, 6, 8, None)             # CART
DT_LEAF = (1, 5, 10)
DT_CCP = (0.0, 0.002, 0.01)
CHI_L = (3, 5, 7, 9, 11)                        # Chi-FRBCS: linguistic labels per attribute
