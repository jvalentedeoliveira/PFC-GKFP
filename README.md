# PFC-GKFP: compact probabilistic fuzzy classifiers

Code, data and per-run results for the paper

> L. Ledo, J. Valente de Oliveira. *Compact probabilistic fuzzy classifiers from Gustafson–Kessel
> clustering with focal point and penalized-likelihood fine-tuning.* Submitted to Pattern Recognition Letters.

Every number, table and figure of the paper and of its supplementary material is produced by the scripts in this
repository, from the data files in `data/`.

## The method (PFC-R)

A probabilistic fuzzy classifier (PFC) is a set of fuzzy if–then rules whose consequents are class probability
distributions. PFC-R builds one in four steps:

1. **Inputs.** At most five original attributes, ranked by Fisher score or by minimum redundancy–maximum relevance
   (mRMR), fitted on the training data only.
2. **Initialization.** Each class is clustered separately with Gustafson–Kessel clustering with a focal point (GKFP),
   giving G<sub>c</sub> ∈ {1, 2, 3} rules per class. Each cluster becomes a rule whose Gaussian fuzzy sets are the
   projections of the cluster on the attributes.
3. **Fine-tuning.** Centres, widths, rule weights and consequents are fitted jointly by maximum likelihood (L-BFGS-B),
   with a Dirichlet prior on the consequents and an ℓ<sub>1</sub> penalty on the inverse widths, which removes
   uninformative conditions. If a penalized fit predicts a single class on the training data, it is redone without the
   penalty (safeguard).
4. **Simplification.** Flat conditions and negligible rules are pruned; similar fuzzy sets (Jaccard similarity > 0.6)
   and rules with identical antecedents are merged.

Every prediction decomposes into the posterior weights of the rules and their class distributions.

## Main results

30 data sets, 10 stratified splits each into training (50%), validation (25%) and test (25%) sets. Every method
chooses its inputs and hyperparameters on the same validation sets and is tested once. Means over the 30 data sets:

| Method | Accuracy | Average rank | Log-loss | Brier score | Rules | Conditions |
|---|---|---|---|---|---|---|
| PFC-R | 0.808 | 3.28 | **0.461** | **0.272** | 4.6 | 14.5 |
| Supervised fuzzy clustering (SFC) | 0.798 | 4.02 | 0.517 | 0.283 | 8.2 | 27.6 |
| Chi-FRBCS (grid-based fuzzy rules) | 0.794 | 4.67 | 1.513 | 0.343 | 83.6 | 344.3 |
| k-nearest neighbours | 0.802 | 3.68 | 0.928 | 0.294 | – | – |
| RBF SVM (Platt scaling) | **0.813** | **2.38** | 0.526 | 0.280 | – | – |
| Decision tree | 0.793 | 5.10 | 1.084 | 0.322 | 20.8 leaves | 125.4 |
| FIGS (sums of small trees) | 0.793 | 4.87 | 0.919 | 0.318 | 13.2 leaves | 54.7 |

- **Accuracy.** PFC-R is significantly less accurate than the SVM. It is significantly more accurate than the
  decision tree, FIGS, Chi-FRBCS and the authors' two earlier designs (Wilcoxon tests with Holm's correction). It does not
  differ significantly from SFC or k-nearest neighbours.
- **Ablation.** No single element of the design changes accuracy significantly. The elements mainly make the rule
  bases smaller and the probabilities better.
- **Limitations.** See Section 5 of the paper: the safeguard is still needed in a quarter of the penalized fits, and
  fine-tuned fuzzy sets are often nested or centred outside the data range.

## Repository layout

```
data/                    the 30 data files as used (see "Data" below)
pfcgk/                   Python implementation and experiment scripts
results/                 per-run results (pickle) and the tables, key numbers and measures used in the paper
validation_against_R/    check that the Python port reproduces the original R code
R/                       the original R functions of the first version (GKFP, inference, Bayesian consequents)
REPRODUCIBILITY.md       detailed notes: every script, every results folder, and how the results were produced
```

Main modules in `pfcgk/`:

| File | Contents |
|---|---|
| `pfcr.py` | PFC-R (class `PFCR`): initialization, fine-tuning, safeguard, pruning and merging |
| `gkfp.py` | GKFP clustering and the two-phase PFC of the first version |
| `models.py` | SFC, Chi-FRBCS and wrappers for k-NN, SVM and decision trees |
| `run_figs.py` | FIGS (imodels) under the same protocol |
| `check_gradients.py` | check of the analytic gradients of the fine-tuning objective (supplementary Section S1) |
| `data.py` | data loading, with the corrections described below |
| `protocol.py` | splits, standardization, Fisher and mRMR rankings, metrics (accuracy, Brier score, log-loss, ECE) |
| `analyze.py` | Friedman with Iman–Davenport, Nemenyi critical difference, Wilcoxon with Holm's correction |

## Installation

Python 3.9 or later with NumPy, SciPy, pandas, scikit-learn, matplotlib and imodels (for FIGS):

```
pip install -r requirements.txt
```

The results were produced with Python 3.13, NumPy 2.5, SciPy 1.18, pandas 3.0, scikit-learn 1.9, matplotlib 3.11 and
imodels 3.0.4.
The data are read from `data/`; set `PFC_DATA` to read them from another folder.

## Quick start

```python
# run from pfcgk/
import numpy as np
import data, protocol as Pr, run_experiment as E
from pfcr import PFCR

X, y, names, _ = data.load("Wine")
C = int(y.max()) + 1
tr, va, te = Pr.stratified_split(y, 0)              # 50/25/25 stratified split
Xtr, Xte, feats, st = E.prep(X, y, tr, te, 4)        # 4 best attributes by Fisher score, standardized on training data
m = PFCR(Gc=1, zeta_rel=0.1, rho=0.005, seed=0).fit(Xtr, y[tr], C)

print([str(names[f]) for f in feats])               # ['Alcohol', 'Flavanoids', 'OD280/OD315', 'Proline']
print(m.n_rules, int(m.M.sum()))                     # 3 rules, 5 conditions
print(np.mean(m.predict(Xte) == y[te]))              # test accuracy 0.953
print(m.predict_proba(Xte[:1]))                      # class probabilities
print(m.rule_posteriors(Xte[:1]))                    # posterior weight of each rule
```

`Gc` is the number of rules per class before simplification, `zeta_rel` the focal-point weight λ (ζ = λN/G),
`rho` the sparsity penalty. In the paper these hyperparameters, the number of attributes and the ranking are selected
on the validation set.

## Reproducing the paper

The stored results in `results/` are enough to regenerate every table and figure in a few minutes. Rerunning the
experiments takes about a day on two cores. Run from `pfcgk/`:

```
# experiments (long)
python run_holdout3.py ../results/holdout3                   # competitors on Fisher inputs and the earlier designs
python run_pfcr.py ../results/pfcr_cls ../results/holdout3    # PFC-R, its ablation variants, competitors on mRMR inputs
python run_pfcr_all.py ../results/pfcr_all_init               # ablation: GKFP on all data instead of each class
python merge_all_init.py ../results/pfcr_cls ../results/pfcr_all_init ../results/pfcr
python run_figs.py ../results/figs                           # FIGS, same splits and selection (about 4 min)

# tables, figures and measures (minutes)
python make_report_figs.py ../results/pfcr ../results/figs ../results/report_pfcr   # Tables 2-4, key_numbers.json
python make_supp_figs.py ../results/pfcr ../results/interp_pfcr/semantic.csv supp_tables.tex ../results/figs   # Tables S1-S9
python make_fig2_figs.py ../results/pfcr fig_tradeoff.pdf ../results/figs > ../results/report_pfcr/fig2_numbers.json   # Fig. 2
python check_gradients.py                                                     # gradients of supplementary Section S1
python fig1_pfcr.py fig_gkfp.pdf '["PFCR", 2, 2, 0.0, 0.0, 1, 1, "fisher"]'   # Fig. 1
python interpret_pfcr.py ../results/pfcr ../results/interp_pfcr semantic      # fuzzy-set measures (Section 5.5)
python interpret_pfcr.py ../results/pfcr ../results/interp_pfcr shape         # nesting of fuzzy sets
python compare_sets.py ../results/interp_pfcr/semantic.csv ../results/interp_ho3/semantic.csv ../results/interp_pfcr/sets.json
python interpret_pfcr.py ../results/pfcr ../results/interp_pfcr select        # choice of the example
python interpret_pfcr.py ../results/pfcr ../results/interp_pfcr example WDBC 0   # Table 5 and Fig. 3
python decisive_classwise.py ../results/pfcr ../results/report_pfcr/decisive_cls.csv
python analyze_all_init.py ../results/pfcr ../results/report_pfcr/decisive_cls.csv ../results/report_pfcr
python tab_data.py tab_data.tex                                               # Table 1
```

Every fit is deterministic (seeds depend on the data set, the split and the number of rules), so reruns reproduce the
stored results exactly. imodels does not pass `random_state` to the trees inside FIGS, which then break ties with
NumPy's global generator; `run_figs.py` seeds that generator before every FIGS fit and checks that each tested model
reproduces its validation accuracy. Two parts of the stored results were produced by patch scripts rather than by a single run:
the safeguard (`patch_safeguard.py`) and the two smaller penalty levels (`patch_rho.py`). Full reruns of several data
sets gave identical results; `REPRODUCIBILITY.md` describes both patches and how they were verified.

## Data

The 30 data sets come from the UCI Machine Learning Repository, KEEL, PRTools and the LKC collection. Table 1 of the
paper lists their sizes, and `pfcgk/data.py` records the source of each file. `data.load` applies these corrections:

- The CTG file contains the 10-class fetal heart rate pattern label, which nearly determines the 3-class target; it
  is removed.
- Constant attributes are removed (Ionosphere, Segmentation). German uses its three numerical attributes, and
  Liver and Vertebral their original attributes.
- Data sets with more than 2000 examples are reduced once to a stratified subset of 2000 (seed 2026), shared by all
  methods.

Some file names differ from the data set names in the paper: `Adult.txt` holds Statlog Australian credit
(Australian), `WBC.txt` holds Wisconsin Diagnostic Breast Cancer (WDBC), `Monk.txt` holds MONK-3 (Monk3) and
`WDVG.txt` holds Waveform.

## Validation against the original R code

`validation_against_R/` runs the original R functions in `R/` (base R only) and the Python port from the same
initial partition on Wine. Prototypes and memberships agree to about 10<sup>−15</sup>, and the predictions are identical.

```
cd validation_against_R
python mk.py && Rscript run.R && python cmp.py
```

## History

The first version of the paper used a two-phase design: GKFP antecedents and Bayesian ideal-region consequents. It
is kept as a baseline (`gkfp.py`, `run_holdout3.py`). The scripts of the earlier revision rounds are kept for
reference and are listed in `REPRODUCIBILITY.md`. December 2026: FIGS added to the comparison (`run_figs.py`,
`results/figs/`, the `*_figs.py` report scripts, which replace `make_report_pfcr.py`, `make_supp_pfcr.py` and
`make_fig2_pfcr.py` for the paper's tables and Fig. 2), and the check of the analytic gradients (`check_gradients.py`).

## Citation

```bibtex
@unpublished{Ledo2026PFCR,
  author = {Ledo, Luiz and Valente de Oliveira, Jos{\'e}},
  title  = {Compact probabilistic fuzzy classifiers from {Gustafson--Kessel} clustering with focal point
            and penalized-likelihood fine-tuning},
  note   = {Submitted to Pattern Recognition Letters},
  year   = {2026}
}
```

## Use of AI tools

Claude (Anthropic) wrote the Python port and the PFC-R code, proposed the design and ran the experiments and
analyses. The authors directed the work, and the paper's declaration of AI use describes this.
