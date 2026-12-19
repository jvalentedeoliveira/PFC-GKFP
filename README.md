# Compact probabilistic fuzzy classifiers through joint likelihood learning and structural simplification

Code, data and per-run results for the paper

> L. Ledo, J. Valente de Oliveira. *Compact probabilistic fuzzy classifiers through joint likelihood learning and
> structural simplification.* Submitted to Pattern Recognition Letters.

Every table, figure and number of the paper and of its supplementary material is produced by the scripts in this
repository, from the data files in `data/`. From the stored results in `results/`, the tables, the figure and most
numbers are regenerated in under a minute; the scripts that refit models take longer.

## The method (PFC-R)

A probabilistic fuzzy classifier (PFC) is a set of fuzzy if–then rules whose consequents are class probability
distributions. PFC-R builds one in four steps:

1. **Inputs.** At most five original attributes, ranked by Fisher score or by minimum redundancy–maximum relevance
   (mRMR), computed on the training data only.
2. **Initialization.** Each class is clustered separately with Gustafson–Kessel clustering with a focal point (GKFP),
   giving G<sub>c</sub> ∈ {1, 2, 3} rules per class. Each cluster becomes a rule whose Gaussian fuzzy sets are the
   projections of the cluster on the attributes.
3. **Joint likelihood learning.** Centres, widths, rule weights and consequents are fitted jointly by maximum
   likelihood (L-BFGS-B, analytic gradients), with a Dirichlet prior on the consequents and an ℓ<sub>1</sub> penalty
   on the inverse widths, which removes uninformative conditions. If a penalized fit predicts a single class on the
   training data, it is redone without the penalty (safeguard).
4. **Structural simplification.** Flat conditions and negligible rules are pruned; similar fuzzy sets (Jaccard
   similarity > 0.6) and rules with identical antecedents are merged.

Every prediction decomposes into the posterior weights of the rules and their class distributions.

## Main results

30 data sets, 10 stratified splits each into training (50%), validation (25%) and test (25%) sets. Every method
chooses its inputs and hyperparameters on the same validation sets (by validation accuracy) and is tested once.
Means over the 30 data sets:

| Method | Accuracy | Average rank | Log-loss | Brier score | Rules | Conditions |
|---|---|---|---|---|---|---|
| PFC-R | 0.808 | 3.28 | **0.461** | **0.272** | 4.6 | 14.5 |
| Supervised fuzzy clustering (SFC) | 0.798 | 4.02 | 0.517 | 0.283 | 8.2 | 27.6 |
| Chi-FRBCS (grid-based fuzzy rules) | 0.794 | 4.67 | 1.513 | 0.343 | 83.6 | 344.3 |
| k-nearest neighbours | 0.802 | 3.68 | 0.928 | 0.294 | – | – |
| RBF SVM (Platt scaling) | **0.813** | **2.38** | 0.526 | 0.280 | – | – |
| Decision tree | 0.793 | 5.10 | 1.084 | 0.322 | 20.8 leaves | 125.4 |
| FIGS (sums of small trees) | 0.793 | 4.87 | 0.919 | 0.318 | 13.2 leaves | 54.7 |

- **Accuracy.** PFC-R is less accurate than the SVM (0.45 points; p<sub>Holm</sub> = 0.038 in the stored results,
  0.079 in a rerun on another machine, see "Reproducibility across machines"). It is significantly more accurate
  than the decision tree, FIGS, Chi-FRBCS and the authors' two earlier designs (Wilcoxon tests with Holm's
  correction), and does not differ significantly from SFC or k-nearest neighbours.
- **Probabilities.** PFC-R has the lowest mean log-loss and Brier score; both are significantly lower than those of
  every other model except the SVM (the Brier score against SFC only just: p<sub>Holm</sub> = 0.0496 stored, 0.053 in
  the rerun).
- **Selection criterion.** With every model selected by validation log-loss or Brier score instead of accuracy,
  PFC-R still has the lowest mean log-loss, and only the SVM's is not significantly higher (supplementary Section S5;
  below).
- **Ablation.** The sparsity penalty is the only element whose effect on accuracy is borderline (p<sub>Holm</sub> =
  0.060 stored, 0.035 in the rerun); no other element changes accuracy significantly. The elements mainly make the
  rule bases smaller and the probabilities better.
- **Limitations.** See the paper: the safeguard is still needed in a quarter of the penalized fits, and fine-tuned
  fuzzy sets are often nested or centred outside the data range.

## Repository layout

```
data/                    the 30 data files as used (see "Data" below)
pfcgk/                   Python implementation and the scripts that produce every result
results/                 per-run results (pickle) and the tables, key numbers and measures of the paper
validation_against_R/    the original R functions and a check that the Python port reproduces them
REPRODUCIBILITY.md       every script and results folder, how the stored results were produced, and checks
```

Modules in `pfcgk/`:

| File | Contents |
|---|---|
| `pfcr.py` | PFC-R (class `PFCR`): class-wise initialization, joint fine-tuning, safeguard, pruning and merging |
| `gkfp.py` | GKFP clustering (port of the R code) and the two-phase PFC of the earlier designs |
| `models.py` | SFC, Chi-FRBCS and wrappers for k-NN, SVM and decision trees |
| `data.py` | data loading, with the corrections described below |
| `protocol.py` | splits, standardization, Fisher and mRMR rankings, metrics (accuracy, Brier score, log-loss, ECE) |
| `run_experiment.py`, `grids.py` | shared definitions (inputs, seeds, models, evaluation) and hyperparameter grids |
| `analyze.py` | Friedman test with Iman–Davenport correction, Nemenyi critical difference, Wilcoxon tests with Holm's correction |
| `run_baselines.py` | competitors on Fisher-ranked inputs and the earlier two-phase designs |
| `run_pfcr.py` | PFC-R, its ablation variants and the competitors on mRMR-ranked inputs |
| `run_pfcr_all.py`, `merge_all_init.py` | ablation: GKFP on all training data instead of each class |
| `run_figs.py`, `merge_figs.py` | FIGS (imodels) under the same protocol |
| `make_tables.py` | Tables 2–3, supplementary Table S10 and `key_numbers.json` |
| `make_supp_tables.py` | supplementary Tables S1–S9 |
| `make_fig1.py` | Fig. 1 (accuracy against number of conditions) and the numbers of Section 5.4 |
| `tab_data.py` | Table 1 (data sets) |
| `interpret_pfcr.py`, `interpret_baselines.py`, `interpret.py`, `compare_sets.py` | transparency measures (Section 5.5), Table 4, clustering stability (Section 5.2) |
| `decisive_classwise.py`, `analyze_all_init.py` | class-wise against all-data initialization (Section 5.2) |
| `provenance_numbers.py` | numbers of Section 5.1 from the two earlier runs of PFC-R |
| `check_gradients.py` | check of the analytic gradients (supplementary Section S1) |
| `check_refit.py`, `rerun_pfcr.py`, `compare_rerun.py` | reproducibility across machines (supplementary Section S3) |
| `run_select_criteria.py`, `select_criteria.py`, `svm_prob_accuracy.py`, `compare_criteria.py` | selection by validation log-loss or Brier score (supplementary Section S5) |
| `patch_safeguard.py`, `patch_rho.py` | how parts of `results/pfcr` were produced (see `REPRODUCIBILITY.md`) |

## Installation

Python 3.9 or later with NumPy, SciPy, pandas, scikit-learn, matplotlib and imodels (for FIGS):

```
pip install -r requirements.txt
```

The results were produced with Python 3.13, NumPy 2.5, SciPy 1.18, pandas 3.0, scikit-learn 1.9, matplotlib 3.11 and
imodels 3.0.4. The data are read from `data/`; set `PFC_DATA` to read them from another folder.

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

`Gc` is the number of rules per class before simplification, `zeta_rel` the focal-point weight λ (ζ = λN/G) and `rho`
the sparsity penalty. In the paper these hyperparameters, the number of attributes and the ranking are selected on the
validation set.

## Reproducing the paper

Run from `pfcgk/`. The first block reruns the experiments (about a day on two cores); the second regenerates every
table, figure and number from the stored results in about a minute (the refitting scripts take longer).

```
# experiments
python run_baselines.py ../results/baselines                        # competitors on Fisher inputs, earlier designs
python run_pfcr.py ../results/pfcr_cls ../results/baselines          # PFC-R, ablation, competitors on mRMR inputs
python run_pfcr_all.py ../results/pfcr_all_init                      # ablation: GKFP on all training data
python merge_all_init.py ../results/pfcr_cls ../results/pfcr_all_init ../results/pfcr
python run_figs.py ../results/figs                                   # FIGS (a few minutes)

# tables, figure and numbers
python tab_data.py ../results/report/tab_data.tex                                         # Table 1
python make_tables.py ../results/pfcr ../results/figs ../results/report                   # Tables 2-3, S10, key_numbers.json
python make_fig1.py ../results/pfcr ../results/report/fig1.pdf ../results/figs > ../results/report/fig1_numbers.json   # Fig. 1, Section 5.4
python interpret_pfcr.py ../results/pfcr ../results/interp semantic                      # fuzzy-set measures (Section 5.5)
python interpret_pfcr.py ../results/pfcr ../results/interp shape                         # nesting of fuzzy sets
python interpret_pfcr.py ../results/pfcr ../results/interp select                        # choice of the example
python interpret_pfcr.py ../results/pfcr ../results/interp/example example WDBC 0        # Table 4
python interpret_baselines.py ../results/baselines ../results/interp_baselines           # earlier designs; clustering stability (Section 5.2)
python compare_sets.py ../results/interp/semantic.csv ../results/interp_baselines/semantic.csv ../results/interp/sets.json
python decisive_classwise.py ../results/pfcr ../results/report/decisive_cls.csv
python analyze_all_init.py ../results/pfcr ../results/report/decisive_cls.csv ../results/report   # Section 5.2
python provenance_numbers.py ../results/provenance ../results/pfcr > ../results/report/provenance_numbers.json   # Section 5.1
python make_supp_tables.py ../results/pfcr ../results/interp/semantic.csv ../results/report/supp_tables.tex ../results/figs   # Tables S1-S9
python check_gradients.py                                                                # Section S1
```

Sections S3 and S5 of the supplement have their own commands below.

### Reproducibility across machines (supplementary Section S3)

Every fit is deterministic on a given machine (seeds depend on the data set, the split and the number of rules), but
a rerun on another machine does not always reproduce every stored PFC-R fit. L-BFGS-B on the non-convex fine-tuning
objective amplifies differences in the last bits of floating-point arithmetic, which depend on the BLAS kernel that
OpenBLAS selects for the CPU. With Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 and the OpenBLAS 0.3.34 bundled with
NumPy, one thread per process:

- The stored results regenerate every table, key number and figure exactly (checked on both machines below).
- **Machine 1** (Intel Xeon with AVX-512 on which OpenBLAS selects the Haswell kernel by itself). `check_refit.py`
  refitted the 300 selected PFC-R models: the stored test accuracy was reproduced for 160 of them with the Haswell
  kernel and for 277 with `OPENBLAS_CORETYPE=SkylakeX`; the others are on CTG, Faults, Segmentation and Waveform.
  `rerun_pfcr.py` (the whole PFC-R grid, SkylakeX) reproduced 96.9% of the 131,720 PFC-R validation scores, 96.5% of
  the 1,800 selections of PFC-R and its five ablation variants and 93.2% of their test accuracies (mean accuracy
  0.8089 instead of 0.8085). Recomputed from that rerun, three borderline comparisons change significance: SVM vs
  PFC-R in accuracy (p<sub>Holm</sub> 0.038 stored, 0.079 rerun), PFC-R vs the variant without penalty (0.060, 0.035)
  and PFC-R vs SFC in Brier score (0.0496, 0.053). The paper gives both values.
- **Machine 2** (Intel Xeon, CPU family 6, model 207, on which OpenBLAS selects the SkylakeX kernel by itself). The
  stored results were reproduced exactly: all 52,320 validation scores of the PFC-R main grid, the selected
  configuration and test metrics of PFC-R and of every competitor in all 300 runs, and `check_refit.py` on CTG,
  Faults, Segmentation and Waveform (40 of 40). The ablation variants were not rerun there.

To come as close as possible to the stored results, run the PFC-R scripts with `OPENBLAS_CORETYPE=SkylakeX` (on a CPU
with AVX-512) and `OMP_NUM_THREADS=1`. `interpret_pfcr.py` and `decisive_classwise.py` refit the selected models;
`interpret_pfcr.py` marks a refit whose test accuracy differs from the stored one in the `reproduced` column of
`semantic.csv` instead of stopping.

```
OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=1 python check_refit.py ../results/pfcr ../results/reproducibility/refit_skylakex.csv
OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=1 python rerun_pfcr.py ../results/reproducibility/pfcr_rerun ../results/pfcr   # about 1.5 h on 2 cores
python compare_rerun.py ../results/pfcr ../results/reproducibility/pfcr_rerun /tmp/merged
python make_tables.py /tmp/merged ../results/figs ../results/reproducibility/report_from_rerun
```

### Selection by validation log-loss or Brier score (supplementary Section S5)

The paper selects every model by validation accuracy. `run_select_criteria.py` fits again every configuration of
PFC-R (main grid) and of the competitors on the same splits, with the same grids, inputs and seeds, and records
validation accuracy, log-loss and Brier score and the test metrics of each. `select_criteria.py` selects each model
by each criterion and checks that selection by accuracy reproduces `results/pfcr` and `results/figs` (it did, for all
nine models in all 300 runs, on machine 2). `svm_prob_accuracy.py` gives the SVM's accuracy as the argmax of its
Platt-scaled probabilities (selected by log-loss, the plain SVC of the chosen configuration had the accuracy of the
majority class in 56 of 300 runs). `compare_criteria.py` writes the statistics, the per-data-set means and Table S11
to `results/select_criteria/report/`.

```
OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=1 python run_select_criteria.py ../results/select_criteria ../results/pfcr ../results/figs   # 2.5 h on 2 cores
python select_criteria.py ../results/select_criteria ../results/pfcr ../results/figs     # check of the accuracy arm
OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=1 python svm_prob_accuracy.py ../results/select_criteria
python compare_criteria.py ../results/select_criteria ../results/pfcr ../results/figs ../results/select_criteria/report
```

### FIGS and how the stored results were produced

imodels does not pass `random_state` to the trees inside FIGS, which then break ties with NumPy's global generator;
`run_figs.py` seeds that generator before every FIGS fit and checks that each tested model reproduces its validation
accuracy.

`results/pfcr` was produced in three steps rather than by one run of `run_pfcr.py`: a first run, the safeguard added
afterwards by `patch_safeguard.py`, and the two smaller penalty levels added by `patch_rho.py`. Every fit is
deterministic and its seed does not depend on ρ, so the result equals a single run of the current `run_pfcr.py`; full
reruns of several data sets confirmed it, and on machine 2 the whole PFC-R main grid was reproduced exactly (above).
The two earlier states are kept in `results/provenance/`, because Section 5.1 quotes two numbers from them;
`REPRODUCIBILITY.md` gives the details.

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

`gkfp.py` ports the authors' original R functions (`validation_against_R/R/`). `validation_against_R/` runs the R
functions (base R only) and the Python port from the same initial partition on Wine. Prototypes and memberships agree
to about 10<sup>−15</sup>, and the predictions are identical.

```
cd validation_against_R
python mk.py && Rscript run.R && python cmp.py
```

## Citation

```bibtex
@unpublished{Ledo2026PFCR,
  author = {Ledo, Luiz and Valente de Oliveira, Jos{\'e}},
  title  = {Compact probabilistic fuzzy classifiers through joint likelihood learning and structural
            simplification},
  note   = {Submitted to Pattern Recognition Letters},
  year   = {2026}
}
```

## Use of AI tools

Claude (Anthropic) wrote the Python port and the PFC-R code. The authors directed the work, and the paper's
declaration of AI use describes this.
