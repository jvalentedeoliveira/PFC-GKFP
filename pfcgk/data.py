"""Data loading for the PFC/GKFP experiments.

Mirrors the R loader of the authors (carregar_teste1.R / carregar_datasets.R) but
fixes the problems found while checking the files against Table 1 of the paper:

* CTG: column 22 is the 10-class FHR-pattern label (CLASS), which almost determines
  the 3-class NSP target in the last column -> removed (target leakage).
* Constant columns are removed (Ionosphere col. 2, Segmentation col. 3).
* Liver and Vertebral use their original attributes (the R loader added derived
  features chosen outside the evaluation protocol).
* "Adult.txt" holds the Statlog Australian credit data (690 x 14, 383/307) -> named Australian.
* Data sets larger than N_MAX are replaced by a fixed stratified random subset of
  N_MAX examples (seed 2026), identical for every method and run.

Every data set is returned as (X, y, feature_names) with y coded 0..C-1.
"""
import os
import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("PFC_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
N_MAX = 2000
SUBSAMPLE_SEED = 2026

WINE_NAMES = ["Alcohol", "Malic acid", "Ash", "Alcalinity of ash", "Magnesium", "Total phenols",
              "Flavanoids", "Nonflavanoid phenols", "Proanthocyanins", "Colour intensity", "Hue",
              "OD280/OD315", "Proline"]
PIMA_NAMES = ["Pregnancies", "Glucose", "Blood pressure", "Skin thickness", "Insulin", "BMI",
              "Pedigree", "Age"]
BLOOD_NAMES = ["Recency", "Frequency", "Monetary", "Time"]
HABERMAN_NAMES = ["Age", "Year of operation", "Positive nodes"]
LIVER_NAMES = ["MCV", "Alkphos", "SGPT", "SGOT", "Gamma-GT", "Drinks"]
_W = ["radius", "texture", "perimeter", "area", "smoothness", "compactness", "concavity", "concave points",
      "symmetry", "fractal dimension"]
WDBC_NAMES = [f"Mean {w}" for w in _W] + [f"{w.capitalize()} SE" for w in _W] + [f"Worst {w}" for w in _W]
CTG_NAMES = ["LB", "AC", "FM", "UC", "ASTV", "MSTV", "ALTV", "MLTV", "DL", "DS", "DP", "Width", "Min", "Max",
             "Nmax", "Nzeros", "Mode", "Mean", "Median", "Variance", "Tendency"]
ECOLI_NAMES = ["mcg", "gvh", "lip", "chg", "aac", "alm1", "alm2"]
CLASS_NAMES = {"Wine": ["cultivar 1", "cultivar 2", "cultivar 3"], "Diabetes": ["negative", "positive"],
               "WDBC": ["benign", "malignant"], "CTG": ["normal", "suspect", "pathologic"],
               "Blood": ["no donation", "donation"], "Haberman": ["survived", "died"]}

# name in paper : (file, sep, source/repository, notes)
REGISTRY = {
    "Australian":   ("Adult", ",", "UCI (Statlog)", "file Adult.txt; standardized attributes"),
    "Banana":       ("Banana", r"\s+", "PRTools", ""),
    "Blood":        ("Blood", r"\s+", "UCI", ""),
    "CTG":          ("CTG", r"\s+", "UCI", "NSP target; CLASS column removed"),
    "Diabetes":     ("Diabetes", r"\s+", "UCI", "Pima"),
    "Ecoli":        ("Ecoli", r"\s+", "UCI", ""),
    "Faults":       ("Faults", ",", "UCI", ""),
    "German":       ("German", r"\s+", "UCI (Statlog)", "3 numerical attributes"),
    "Glass":        ("Glass", r"\s+", "UCI", ""),
    "Haberman":     ("Haberman", r"\s+", "UCI", ""),
    "Heart":        ("Heart", ",", "UCI (Statlog)", ""),
    "ILPD":         ("ILPD", ",", "UCI", ""),
    "Ionosphere":   ("Ionosphere", ",", "UCI", "constant attribute removed"),
    "Laryngeal1":   ("Laryngeal1", ",", "LKC", ""),
    "Laryngeal3":   ("Laryngeal3", ",", "LKC", ""),
    "Lithuanian":   ("Lithuanian", r"\s+", "PRTools", ""),
    "Liver":        ("Liver", r"\s+", "UCI", "BUPA"),
    "Magic":        ("Magic", ",", "KEEL", ""),
    "Mammo":        ("Mammo", ",", "KEEL", "complete cases"),
    "Monk3":        ("Monk", r"\s+", "UCI", "MONK-3, full 432-example set"),
    "Phoneme":      ("Phoneme", ",", "KEEL", ""),
    "Segmentation": ("Segmentation", r"\s+", "UCI", "constant attribute removed"),
    "Sonar":        ("Sonar", ",", "UCI", ""),
    "Thyroid":      ("Thyroid", ",", "LKC", ""),
    "Vehicle":      ("Vehicle", ",", "UCI", ""),
    "Vertebral":    ("Vertebral", ",", "UCI", ""),
    "WDBC":         ("WBC", ",", "UCI", ""),
    "Waveform":     ("WDVG", ",", "UCI", "waveform-21"),
    "Weaning":      ("Weaning", ",", "LKC", ""),
    "Wine":         ("Wine", ",", "UCI", ""),
}


def _read(fname, sep):
    df = pd.read_csv(os.path.join(DATA_DIR, fname + ".txt"), sep=sep, header=None, engine="python")
    return df.dropna(axis=1, how="all")


def stratified_subset(y, n_max, seed):
    """Indices of a stratified random subset of size n_max (proportional allocation)."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    alloc = np.floor(counts / counts.sum() * n_max).astype(int)
    # distribute the remainder to the classes with the largest fractional parts
    rem = n_max - alloc.sum()
    frac = counts / counts.sum() * n_max - alloc
    alloc[np.argsort(-frac)[:rem]] += 1
    idx = []
    for c, a in zip(classes, alloc):
        ic = np.flatnonzero(y == c)
        idx.append(rng.choice(ic, size=a, replace=False))
    return np.sort(np.concatenate(idx))


def load(name, n_max=N_MAX):
    fname, sep, _, _ = REGISTRY[name]
    df = _read(fname, sep)
    if name == "CTG":
        df = df.drop(columns=[21])          # FHR pattern CLASS (10 classes) -> leakage
    y_raw = df.iloc[:, -1].to_numpy()
    X = df.iloc[:, :-1].to_numpy(dtype=float)
    keep = X.std(axis=0) > 0                 # drop constant attributes
    X = X[:, keep]
    _, y = np.unique(y_raw, return_inverse=True)
    names = {"Wine": WINE_NAMES, "Diabetes": PIMA_NAMES, "Blood": BLOOD_NAMES, "Haberman": HABERMAN_NAMES,
             "Liver": LIVER_NAMES, "WDBC": WDBC_NAMES, "CTG": CTG_NAMES, "Ecoli": ECOLI_NAMES}.get(name)
    if names is None:
        names = [f"x{j+1}" for j in range(X.shape[1])]
    else:
        names = list(np.asarray(names)[keep])
    n_full = len(y)
    if n_max is not None and len(y) > n_max:
        idx = stratified_subset(y, n_max, SUBSAMPLE_SEED)
        X, y = X[idx], y[idx]
    return X, y, names, n_full


def describe_all():
    rows = []
    for name, (fname, sep, src, note) in REGISTRY.items():
        X, y, _, n_full = load(name)
        cnt = np.bincount(y)
        rows.append(dict(Dataset=name, N=len(y), N_full=n_full, D=X.shape[1], C=len(cnt),
                         min_class=int(cnt.min()), max_class=int(cnt.max()), Source=src, Note=note))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(describe_all().to_string(index=False))
