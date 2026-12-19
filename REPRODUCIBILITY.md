# Reproducibility notes

Code, data files as used and per-run results for "Compact probabilistic fuzzy classifiers through joint likelihood
learning and structural simplification" (L. Ledo, J. Valente de Oliveira). Every script runs from `pfcgk/`.

## Protocol

30 data sets; for each, 10 stratified splits (seed 1000·i + r for data set i and split r) into training (50%),
validation (25%) and test (25%) sets. Every method chooses its inputs (the d ∈ {2, 3, 4, 5} best attributes ranked by
Fisher score or by mRMR on the training set, all attributes when D ≤ 5) and its hyperparameters on the validation set
after fitting on the training set; the configuration with the best validation accuracy is selected (ties: the first
in grid order) and tested once, as it was fitted. Refitting the selected configuration on training + validation data
is a sensitivity analysis (supplementary Table S5). Clustering steps (GK, GKFP, SFC) run from 5 random initial
partitions and keep the best training objective. Seeds depend only on the data set, the split, the number of rules and
the phase (fit on training data, or refit), so every fit is deterministic on a given machine.

Grids (`grids.py`, and `run_pfcr.py` for PFC-R):

| Method | Grid |
|---|---|
| PFC-R | ranking {Fisher, mRMR} × d × G<sub>c</sub> ∈ {1, 2, 3} × λ ∈ {0, 0.1} × ρ ∈ {0.02, 0.01, 0.005, 0}; Dirichlet α = 1, κ = 10<sup>−4</sup> |
| SFC | G = g·C, g ∈ {1, 2, 3, 4} |
| Chi-FRBCS | L ∈ {3, 5, 7, 9, 11} labels |
| KNN | k ∈ {1, 3, 5, 7, 9, 11, 15, 21, 31, 45, 61} |
| SVM (RBF) | C ∈ {0.01, 0.1, 1, 10, 100, 1000}, γ ∈ {0.01, 0.1, 1, 10, 100}/d; probabilities by Platt scaling (`CalibratedClassifierCV`, sigmoid, internal stratified CV) |
| DT (CART) | depth {1, 2, 3, 4, 6, 8, none} × minimum leaf {1, 5, 10} × ccp {0, 0.002, 0.01}; DT(≤3) restricted to depth ≤ 3, also with Laplace-smoothed leaves |
| FIGS | max_rules ∈ {5, 10, 20} |
| two-phase designs | GK (λ = 0) or GKFP (λ ∈ {0.01, …, 1}) on all training data, G = g·C, diagonal or full covariance, conventional or ideal-region consequents |

Metrics (`protocol.metrics`): accuracy, Brier score (sum over the classes, mean over the examples), log-loss
(probabilities clipped at 10<sup>−6</sup>) and expected calibration error (10 equal-width bins of the top-class
probability). Statistics (`analyze.py`): per data set the mean over the 10 splits; Friedman test with the
Iman–Davenport correction and the Nemenyi critical difference (constants beyond k = 10: studentized-range quantile
/ √2); Wilcoxon signed-rank tests over the 30 data sets with Holm's correction.

## Where each result of the paper comes from

| Paper | Script | Output |
|---|---|---|
| Table 1 (data sets) | `tab_data.py` | `results/report/tab_data.tex` |
| Table 2 (ablation) | `make_tables.py` | `results/report/tab_ablation.tex`; statistics in `key_numbers.json` |
| Table 3 (probabilities and size) | `make_tables.py` | `results/report/tab_calib.tex`; `key_numbers.json` (`calib`, `complexity`) |
| Table 4 (WDBC rule base) | `interpret_pfcr.py … example WDBC 0` | `results/interp/example/tab_example_WDBC.tex`, `example_WDBC.json` |
| Fig. 1 | `make_fig1.py` | `results/report/fig1.pdf`, `fig1_numbers.json` |
| Section 5.1 | `make_tables.py`, `provenance_numbers.py` | `key_numbers.json` (`friedman_acc`, `wilcoxon_acc`, `val_minus_test`, `safeguard*`, `refit`), `provenance_numbers.json` |
| Section 5.2 | `make_tables.py`, `analyze_all_init.py`, `interpret_baselines.py`, `compare_sets.py` | `key_numbers.json` (`friedman_abl`, `wilcoxon_abl*`, `wilcoxon_ref`, `wilcoxon_noft_old`), `all_init.json`, `interp_baselines/stability_summary.json`, `interp/sets.json` |
| Section 5.3 | `make_tables.py`, `compare_criteria.py` | `key_numbers.json` (`calib`), `select_criteria/report/criteria_numbers.json` |
| Section 5.4 | `make_fig1.py`, `make_tables.py` | `fig1_numbers.json`, `key_numbers.json` (`trade_d`, `size`, `figs`) |
| Section 5.5 | `interpret_pfcr.py`, `compare_sets.py` | `interp/semantic.csv`, `shape.csv`, `sets.json`, `example/` |
| Supplement S1 | `check_gradients.py` | printed |
| Supplement S3 | `check_refit.py`, `rerun_pfcr.py`, `compare_rerun.py` | `results/reproducibility/` |
| Supplement S4 (Tables S1–S10) | `make_supp_tables.py`, `make_tables.py` | `results/report/supp_tables.tex`, `tab_main_supp.tex` (S10) |
| Supplement S5 (Table S11) | `run_select_criteria.py`, `select_criteria.py`, `svm_prob_accuracy.py`, `compare_criteria.py` | `results/select_criteria/` |

## Scripts

Library:
- `pfcr.py`: PFC-R (class `PFCR`). Class-wise GKFP initialization (5 starts), joint fine-tuning of centres, widths,
  rule weights and consequents by L-BFGS-B on the penalized negative log-likelihood (Dirichlet prior α = 1 on the
  consequents, ℓ<sub>1</sub> penalty ρ on the inverse widths, analytic gradients; centres, log-weights and logits
  unbounded, widths in [0.05, 20]), safeguard (refit with ρ = 0 when the penalized fit assigns every training example
  to one class), pruning of flat conditions (width ≥ the central 95% range) and negligible rules (mean posterior
  < 0.005), merging of similar fuzzy sets (Jaccard > 0.6 on a 200-point grid) and of rules with identical
  antecedents. Option `init="all"`: GKFP on all the training data (ablation).
- `gkfp.py`: GKFP clustering (`gkfp`, multi-start `gkfp_ms`), port of the R code in `validation_against_R/R/`, and
  the two-phase PFC of the earlier designs (`PFC`).
- `models.py`: SFC (supervised fuzzy clustering, Abonyi & Szeifert 2003), Chi-FRBCS (penalized certainty factors) and
  wrappers for KNN, SVM and DT.
- `data.py`: the data sets (registry, sources and corrections, see README). `protocol.py`: splits, standardization,
  Fisher scores, mRMR ranking (F-statistic / correlation form), metrics. `analyze.py`: statistics.
- `run_experiment.py`: inputs (`prep`), seeds, competitor models, the variants of the two-phase designs and the
  evaluation of a selected configuration (`evaluate`). `grids.py`: the competitors' grids.

Experiments:
- `run_baselines.py OUT_DIR`: competitors on Fisher-ranked inputs and the earlier two-phase designs ("old:PFC" =
  two-phase GKFP, "old:GK-conv" = the GK design of 2017 in the tables).
- `run_pfcr.py OUT_DIR BASELINES_DIR`: PFC-R and its ablation variants (no joint fine-tuning, no merging, ρ = 0,
  GK initialization, Fisher inputs only) and the competitors on mRMR-ranked inputs; the Fisher-input competitors and
  the earlier designs are copied from `BASELINES_DIR`. About 11 h on 2 cores.
- `run_pfcr_all.py OUT_DIR`: the ablation with GKFP on all training data ("PFCR-all"); it also records the
  decisiveness of every tested model (mean over the training set of the posterior-weighted largest class probability
  of the rules). About 5 h on 2 cores. `merge_all_init.py` adds it to the PFC-R results; `results/pfcr/` is the
  merged set.
- `run_figs.py OUT_DIR`: FIGS (imodels 3.0.4) under the same protocol; variants FIGS, FIGS-fisher, FIGS@d=k and
  FIGS@d=all. Class probabilities are the sums of the trees' outputs clipped to [0, 1] and normalized (imodels'
  default softmax caps the largest probability at 0.73 for two classes; its metrics are kept under `softmax`). Each
  fit seeds NumPy's global generator, which imodels uses to break ties, and every tested model is checked to
  reproduce its validation accuracy. A few minutes. `merge_figs.py` adds FIGS to the PFC-R results when reporting.

Reports (from the stored results):
- `make_tables.py PFCR_DIR FIGS_DIR OUT_DIR`, `make_supp_tables.py PFCR_DIR SEMANTIC_CSV OUT_TEX FIGS_DIR`,
  `make_fig1.py PFCR_DIR OUT_PDF FIGS_DIR`, `tab_data.py OUT_TEX`.
- `interpret_pfcr.py PFCR_DIR OUT_DIR semantic|shape|select|example`: refits the tested PFC-R models (and their
  no-merging variants) and measures their fuzzy sets: distinct sets per used attribute, coverage of the training
  range (membership ≥ 0.5), maximum similarity of two sets of an attribute, share of sets centred outside the data
  range, nesting of one set inside another, smallest peak membership within the range; `select` applies the stated
  criteria for the example (data sets with documented attribute names, runs in which PFC-R has at most 12
  conditions, every fuzzy set reaching membership 0.5 within the training range, some attribute with two or more
  sets; the rule base that nests least); `example` writes Table 4.
- `interpret_baselines.py BASELINES_DIR OUT_DIR`: the same measures for the two-phase GKFP design and SFC
  (`semantic.csv`), and GK against GKFP on the first split (d = 3, G = 2C, five initial partitions): adjusted Rand
  index between partitions, conditioning, coverage and overlap (`stability.csv`, `stability_summary.json`).
- `compare_sets.py`: Wilcoxon tests of the fuzzy-set measures (`interp/sets.json`).
- `decisive_classwise.py`: refits the 300 selected class-wise PFC-R models (test accuracy checked against the stored
  one) and measures their decisiveness; `analyze_all_init.py`: paired comparison of class-wise and all-data
  initialization (`all_init.json`, `all_init_per_dataset.csv`).
- `provenance_numbers.py`: the two numbers of Section 5.1 that come from earlier runs (below).
- `check_gradients.py`: writes out the gradients of supplementary Section S1 independently of `pfcr.py` and compares
  them with central finite differences (largest absolute difference about 4·10<sup>−10</sup>) and with the gradient
  that `pfcr.py` passes to L-BFGS-B (differences of order 10<sup>−16</sup>).

## How `results/pfcr` was produced

`results/pfcr` equals one run of the current `run_pfcr.py` (with `run_pfcr_all.py` merged in), but it was produced in
three steps:

1. A first run with ρ ∈ {0.02, 0} and no safeguard (`results/provenance/pfcr_before_safeguard/`). The penalty left
   single-class rule bases in some refits; PFC-R lost 2.2 points of accuracy on refitting.
2. `patch_safeguard.py` added the safeguard. It refits, with the safeguard, every fine-tuned configuration with ρ > 0
   (the only ones the safeguard can change, since every fit is deterministic), reselects every variant and
   re-evaluates the selected PFC-R models. Full reruns of Lithuanian, Haberman and Wine gave identical validation
   scores, selections and test and refit metrics. Result: `results/provenance/pfcr_rho02/`.
3. `patch_rho.py` added ρ ∈ {0.01, 0.005}: it fits only the configurations with the new values (seeds do not depend
   on ρ), rebuilds the rows in the order of the final grid (so the tie rule still prefers the larger penalty),
   reselects and re-evaluates the selected configurations that changed, for the class-wise and the all-data designs.
   On Haberman a full rerun with the final grid gave 0 differences. With the finer grid PFC-R gained 0.3 points of
   mean accuracy (0.805 to 0.808) and lost 2.5 conditions (17.0 to 14.5).

`provenance_numbers.py` recomputes the numbers quoted in Section 5.1 from the two earlier states. `run_pfcr.py` records
the validation fits redone by the safeguard (`safeguarded_val` of each split), as `patch_safeguard.py` and
`patch_rho.py` did for the stored results (a fresh run on Wine recorded the same fits). The safeguard was
triggered in 9610 of the 39,700 penalized fits made during model selection (33%, 23% and 16% for ρ = 0.02, 0.01 and
0.005; `key_numbers.json`, `safeguard_by_rho`).

## Reproducibility across machines

Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1, the OpenBLAS 0.3.34 bundled with NumPy, one thread per
process (`OMP_NUM_THREADS=1`).

- From the stored results, every reporting script regenerates its output exactly (tables, key numbers, figure;
  checked on both machines below).
- Machine 1: Intel Xeon with AVX-512 on which OpenBLAS selects the Haswell kernel by itself.
  - One configuration (Wine, run 0, d = 5, G<sub>c</sub> = 1, λ = 0, ρ = 0, no merging) has validation accuracy 0.8222
    in `results/pfcr` and 0.8444 with the Haswell kernel, whatever the number of threads; with
    `OPENBLAS_CORETYPE=SkylakeX` it gives 0.8222 again.
  - `check_refit.py` (refit of the 300 selected PFC-R models): stored test accuracy reproduced for 160 (Haswell) and
    277 (SkylakeX); `results/reproducibility/refit_haswell.csv`, `refit_skylakex.csv`.
  - `rerun_pfcr.py` (the whole PFC-R grid of `run_pfcr.py`, competitors copied; SkylakeX; about 1.5 h on 2 cores),
    `results/reproducibility/pfcr_rerun/`: 96.9% of the 131,720 PFC-R validation scores, 96.5% of the 1,800
    selections (PFC-R and five ablation variants) and 93.2% of their test accuracies reproduced; selections changed
    only on CTG, Faults, Segmentation and Waveform. Mean accuracy 0.8089 against 0.8085 (identical on 26 data sets),
    log-loss 0.4604 against 0.4607, conditions 14.46 against 14.49 (`rerun_comparison.json`).
  - `compare_rerun.py` then `make_tables.py` recompute the statistics from the rerun
    (`results/reproducibility/report_from_rerun/`). Three borderline comparisons change significance: SVM vs PFC-R in
    accuracy (p<sub>Holm</sub> 0.038 stored, 0.079 rerun), PFC-R vs the variant without penalty (0.060, 0.035) and
    PFC-R vs SFC in Brier score (0.0496, 0.053). One further unadjusted p, not reported in the paper (number of conditions
    of PFC-R against the GK-initialization variant), goes from 0.092 to 0.042 (Holm 0.37 to 0.17). The fuzzy-set measures of Section 5.5 are unchanged at the precision reported.
- Machine 2: Intel Xeon, CPU family 6, model 207, on which OpenBLAS selects the SkylakeX kernel by itself. The
  selection run of Section S5 reproduced exactly all 52,320 validation scores of the PFC-R main grid (joint
  fine-tuning and merging) and the selected configuration and test metrics of PFC-R and of every competitor in all
  300 runs; `check_refit.py` reproduced 40 of 40 selected PFC-R models on CTG, Faults, Segmentation and Waveform, with
  or without `OPENBLAS_NUM_THREADS=1`. The differences on machine 1 therefore lie with that machine, not with the code
  or the thread settings. The ablation variants were not rerun on machine 2.

## Selection by validation log-loss or Brier score (supplementary Section S5)

`run_select_criteria.py` refits, on the same splits with the same grids, inputs and seeds as `run_baselines.py`,
`run_pfcr.py` and `run_figs.py`, every configuration of PFC-R (main grid; 52,320 fits) and of SFC, Chi-FRBCS, KNN,
SVM, DT and FIGS, and records the validation accuracy, log-loss and Brier score and the test accuracy, log-loss,
Brier score, ECE and size of each (tested as fitted). Rows are stored in the order of the stored validation lists, so
ties go to the same configuration. Validation metrics come from the model that the main experiment validates (DT: the
tree with random_state 0; SVM: the plain SVC for accuracy, the Platt-scaled SVC for log-loss and Brier score).
DT(≤3) and its Laplace-smoothed version are each selected on their own validation probabilities. The earlier designs
are not re-selected. 2 h 29 min on 2 cores (`OPENBLAS_CORETYPE=SkylakeX`, `OMP_NUM_THREADS=1`); output saved after
every split (`partial/`), so an interrupted run resumes.

- `select_criteria.py`: selection by each criterion (accuracy: highest, ties to the first; losses: lowest, ties to the
  first). Its check: selection by accuracy reproduces the stored selected configuration and test metrics (accuracy,
  log-loss, Brier score, ECE to 10<sup>−9</sup>) of all nine models in all 300 runs.
- `svm_prob_accuracy.py`: refits the Platt-scaled SVC of the configuration selected by each criterion, checks that its
  test log-loss equals the stored one, and records the accuracy of the argmax of its probabilities
  (`svm_prob_accuracy.json`). Selected by log-loss (Brier score), the plain SVC had mean accuracy 0.789 (0.797)
  against 0.813 under accuracy selection, and its test accuracy equalled the majority-class frequency in 56 (46) of
  300 runs; Table S11 therefore gives, for these two criteria, the argmax accuracy (0.816, 0.817; 0.809 for the
  accuracy-selected configurations).
- `compare_criteria.py`: means, average ranks, Friedman tests, Wilcoxon–Holm tests of PFC-R against the other models
  under each criterion, and Wilcoxon tests of log-loss and Brier selection against accuracy selection within each
  model (`results/select_criteria/report/criteria_numbers.json`); per-data-set means (`criteria_by_dataset.csv`;
  `svm_plain_svc_acc` is the plain SVC's accuracy) and Table S11 (`tab_criteria_supp.tex`).

## Results folders

| Folder | Contents |
|---|---|
| `results/baselines/` | `run_baselines.py`: per data set, the validation accuracy of every configuration, the selections and their test and refit metrics |
| `results/pfcr/` | `run_pfcr.py` + `run_pfcr_all.py` merged: the same for PFC-R, its ablation and all competitors (plus the configurations rescued by the safeguard) |
| `results/pfcr_all_init/` | `run_pfcr_all.py` output (all-data initialization), before the merge |
| `results/figs/` | `run_figs.py` output |
| `results/report/` | tables (`tab_main_supp.tex` is supplementary Table S10), `key_numbers.json`, `fig1.pdf`, `fig1_numbers.json`, `all_init.json`, `decisive_cls.csv`, `provenance_numbers.json`, `supp_tables.tex`, `tab_data.tex` |
| `results/interp/` | fuzzy-set measures of PFC-R (`semantic.csv`, `shape.csv`, `sets.json`), candidates and the example (Table 4) |
| `results/interp_baselines/` | fuzzy-set measures of the earlier designs and SFC; clustering stability |
| `results/reproducibility/` | Section S3: refit checks, rerun of PFC-R on machine 1 and the statistics recomputed from it |
| `results/select_criteria/` | Section S5: all configurations scored by three criteria, SVM argmax accuracies, report |
| `results/provenance/` | the two earlier states of `results/pfcr` (before the safeguard; before the finer ρ grid) |

The pickles hold plain Python containers (dicts, lists, tuples, floats); `analyze.load_all(folder)` loads a folder.
