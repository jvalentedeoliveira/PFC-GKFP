# Reproducibility notes

Code, data files as used and per-run results for "Compact probabilistic fuzzy classifiers from Gustafson–Kessel clustering with focal point and penalized-likelihood fine-tuning" (L. Ledo, J. Valente de Oliveira). Repository: https://github.com/jvalentedeoliveira/PFC-GKFP

Python 3 (NumPy, SciPy, pandas, scikit-learn, matplotlib; imodels for FIGS). All numbers, tables and figures of the revised manuscript
and of the supplementary material are produced by these scripts.

## Main experiment (PFC-R, this revision)
10 stratified splits per data set into training (50%), validation (25%) and test (25%) sets. Every method chooses its
inputs (the d in {2,3,4,5} best attributes ranked by Fisher score or by mRMR, all attributes when D <= 5) and its
hyperparameters on the validation set after fitting on the training set; the selected model is tested once, as it was
fitted. Refitting on training + validation data is a sensitivity analysis. Clustering steps run from 5 random
initial partitions and keep the best training objective.

- `pfcgk/pfcr.py`: PFC-R. Class-wise GKFP initialization (multi-start), joint fine-tuning of centres, widths, rule
  weights and consequents by L-BFGS-B on the penalized log-likelihood (Dirichlet prior alpha = 1 on the consequents,
  L1 penalty rho on inverse widths, analytic gradients), pruning of flat conditions and negligible rules, merging of
  similar fuzzy sets (Jaccard > 0.6) and of rules with identical antecedents.
- `pfcgk/protocol.py`: `mrmr_order` (F-statistic / correlation form of mRMR) besides Fisher ranking.
- `pfcgk/run_pfcr.py`: the experiment. PFC-R grid: ranking x d x G_c in {1,2,3} x lambda in {0, 0.1} x rho in {0, 0.005, 0.01, 0.02} (now the default `RHOS` in `run_pfcr.py`; the stored results added the two smaller values with `patch_rho.py`, below)
  (+ variants without fine-tuning and without merging for the ablation); competitors on mRMR inputs are scored here,
  their Fisher-input scores are taken from `results/holdout3` (same seeds). Saves after every split.
- `pfcgk/make_report_pfcr.py`: Tables 2-4 and `key_numbers.json` (Friedman, Nemenyi CD, Wilcoxon-Holm, refit, collapses).
- `pfcgk/make_supp_pfcr.py`: supplementary Tables S1-S9.
- `pfcgk/run_figs.py` (added December 2026): FIGS (fast interpretable greedy-tree sums, imodels 3.0.4) under the same
  protocol: the same splits and candidate inputs (Fisher or mRMR, d = 2..5), max_rules in {5, 10, 20} chosen on the
  validation set, tested as fitted and after refitting; variants FIGS, FIGS-fisher, FIGS@d=k and FIGS@d=all. Class
  probabilities are the sums of the trees' outputs clipped to [0, 1] and normalized (imodels' default softmax caps the
  largest probability at 0.73 for two classes; its metrics are kept under `softmax`). imodels does not pass
  `random_state` to the trees inside FIGS, which break ties with NumPy's global generator, so each fit seeds that
  generator and every tested model is checked to reproduce its validation accuracy. `results/figs/*.pkl`.
- `pfcgk/merge_figs.py`: adds the FIGS selections to the PFC-R results (runs matched by index, checked by sizes).
- `pfcgk/make_report_figs.py`, `pfcgk/make_supp_figs.py`, `pfcgk/make_fig2_figs.py`: Tables 2-4, key numbers,
  supplementary Tables S1-S9 and Fig. 2 with FIGS among the compared methods; these produce the paper's tables and
  figure (the `*_pfcr.py` versions give the same tables without FIGS). Nemenyi constants beyond k = 10 are the
  studentized range quantiles divided by sqrt(2).
- `pfcgk/check_gradients.py`: writes out the gradients of supplementary Section S1 independently of `pfcr.py` and
  compares them with central finite differences (largest absolute difference about 4e-10) and with the gradient that
  `pfcr.py` passes to L-BFGS-B (differences of order 1e-16).
- `pfcgk/interpret_pfcr.py`: transparency measures of the tested models (rules, conditions, distinct sets, coverage,
  maximum similarity, share of sets centred outside the data range, nesting of one set inside another, smallest peak
  membership within the data range), choice of the example, Table 5 and Fig. 3. The example is, among the data sets
  with documented attribute names and the runs in which PFC-R has at most 12 conditions, every fuzzy set reaches
  membership 0.5 within the training range and some attribute has two or more sets, the rule base that nests least.
- `pfcgk/fig1_pfcr.py`, `pfcgk/fig2_tradeoff_pfcr.py`: Figures 1 and 2.
- `results/pfcr/*.pkl`: per-run results with the safeguard (validation score of every configuration, selections, test
  metrics as fitted and after refitting, sizes, safeguarded configurations). `results/pfcr_before_safeguard/`: the same
  before the safeguard existed. `results/pfcr_verify_full_rerun/`: full reruns of three data sets used to verify the patch. `results/report_pfcr/`, `results/interp_pfcr/`: tables, key numbers and measures used
  in the paper.

```
cd pfcgk
python run_holdout3.py ../results/holdout3                       # Fisher-input competitors and earlier designs
python run_pfcr.py ../results/pfcr ../results/holdout3           # about 11 h on 2 cores with the final rho grid (includes the safeguard)
python run_figs.py ../results/figs                               # FIGS, about 4 min on 2 cores
python make_report_figs.py ../results/pfcr ../results/figs ../results/report_pfcr
python interpret_pfcr.py ../results/pfcr ../results/interp_pfcr semantic
python compare_sets.py ../results/interp_pfcr/semantic.csv ../results/interp_ho3/semantic.csv ../results/interp_pfcr/sets.json
python interpret_pfcr.py ../results/pfcr ../results/interp_pfcr shape
python interpret_pfcr.py ../results/pfcr ../results/interp_pfcr select
python interpret_pfcr.py ../results/pfcr ../results/interp_pfcr example WDBC 0
python make_supp_figs.py ../results/pfcr ../results/interp_pfcr/semantic.csv supp_tables.tex ../results/figs
python make_fig2_figs.py ../results/pfcr fig_tradeoff.pdf ../results/figs > ../results/report_pfcr/fig2_numbers.json
python check_gradients.py
python fig1_pfcr.py fig_gkfp.pdf '["PFCR", 2, 2, 0.0, 0.0, 1, 1, "fisher"]'
```

Safeguard (pfcr.py, Sec. 3.4 of the paper): when a penalized fit (rho > 0) assigns every training example to the same
class, for instance because the penalty removed every condition, the whole fit is redone from the same initialization
with rho = 0. It was triggered in 9610 of the 39,700 penalized fits made during model selection (33%, 23% and 16% for
rho = 0.02, 0.01 and 0.005).

`pfcgk/patch_safeguard.py` produced `results/pfcr` from the runs made before the safeguard existed: it refits, with the
safeguard, every fine-tuned configuration with rho > 0 (the only ones the safeguard can change; it checks that the
validation scores of those it does not change are identical), reselects every variant and re-evaluates the selected
PFC-R models. Every fit is deterministic, so this gives the same results as a full rerun of `run_pfcr.py` with the
safeguard; full reruns of Lithuanian, Haberman and Wine (`verify`) gave identical validation scores, selections and
test and refit metrics. Running `run_pfcr.py` from scratch with the current `pfcr.py` reproduces `results/pfcr`.

## Ablation: GKFP on all the training data instead of each class

`pfcr.py` has an option `init="all"`: GKFP clusters all the training data into G = G_c * C clusters (zeta = lambda N / G,
focal point at the barycenter of the data, 5 starts); initial rule weights are the cluster masses and initial
consequents the membership-weighted class frequencies with the same Dirichlet smoothing. Everything else is as in
PFC-R (same splits, seeds, inputs, grid, fine-tuning, safeguard, simplification, selection and tie rule).

- `pfcgk/run_pfcr_all.py`: fits the grid with `init="all"` and selects "PFCR-all" (with merging, the counterpart of
  PFC-R) and "PFCR-all-nomerge"; it also records the decisiveness of every tested model (mean over the training set of
  the posterior-weighted largest class probability of the rules). Raw output: `results/pfcr_all_init/`.
- `pfcgk/merge_all_init.py`: adds those selections to the PFC-R results; `results/pfcr/` is the merged set, from which
  every table is made (the class-wise results in it are unchanged).
- `pfcgk/decisive_classwise.py`: refits the 300 selected class-wise PFC-R models (test accuracy reproduced exactly in
  all 300) and measures their decisiveness the same way.
- `pfcgk/analyze_all_init.py`: paired comparison (accuracy, log-loss, Brier, ECE, size, refit, two-class against
  multi-class data sets, selections, safeguard, decisiveness): `results/report_pfcr/all_init.json` and
  `all_init_per_dataset.csv`.

```
python run_pfcr_all.py ../results/pfcr_all_init                  # about 5 h on 2 cores
python merge_all_init.py ../results/pfcr_safeguard ../results/pfcr_all_init ../results/pfcr
python decisive_classwise.py ../results/pfcr ../results/report_pfcr/decisive_cls.csv
python analyze_all_init.py ../results/pfcr ../results/report_pfcr/decisive_cls.csv ../results/report_pfcr
```
(`../results/pfcr_safeguard` stands for the output of `run_pfcr.py` above, before the merge.)

Result (final grid): the same accuracy (0.808 for both; class-wise better on 20 data sets, worse on 8; Wilcoxon
p = 0.15), log-loss and size; the class-wise rules are slightly more decisive (0.883 against 0.868; p = 7e-4).

## Finer grid for the sparsity penalty

With rho in {0, 0.02} the safeguard was triggered in a third of the penalized fits, so the grid was extended to
rho in {0, 0.005, 0.01, 0.02}. `pfcgk/patch_rho.py` fits only the configurations with the new rho values (fits are
deterministic and their seeds do not depend on rho), rebuilds the rows in the order of the new grid (so the tie rule,
first configuration in grid order, prefers the larger penalty as before), reselects every variant and re-evaluates the
selected configurations that changed. On Haberman, a full rerun of `run_pfcr.py` and `run_pfcr_all.py` with the new
grid gave identical validation scores, selections and test/refit metrics (0 differences). `results/pfcr_rho02/` holds
the results with rho in {0, 0.02} (the version before this change); `results/pfcr/` holds the final results.

```
python patch_rho.py cls ../results/pfcr_rho02 ../results/pfcr_rho_cls     # class-wise PFC-R, about 5 h on 2 cores
python patch_rho.py all ../results/pfcr_rho_cls ../results/pfcr           # all-data ablation, about 3.5 h
python make_report_pfcr.py ../results/pfcr ../results/report_pfcr
python decisive_classwise.py ../results/pfcr ../results/report_pfcr/decisive_cls.csv
python analyze_all_init.py ../results/pfcr ../results/report_pfcr/decisive_cls.csv ../results/report_pfcr
```
With the finer grid PFC-R gained 0.3 points of mean accuracy (0.805 to 0.808) and lost 2.5 conditions (17.0 to 14.5).

---

## Earlier designs and previous revision rounds (kept for reference)


Python 3 (NumPy, SciPy, pandas, scikit-learn, matplotlib). All numbers, tables and figures of the
revised manuscript and of the supplementary material are produced by these scripts.

## Protocol in brief
10 stratified splits per data set into training (50%), validation (25%) and test (25%) sets. Every method fits every
configuration of its grid, including the number d <= 5 of Fisher-selected attributes, on the training set and selects
the configuration with the best validation accuracy; the selected model is tested once, as it was fitted. GK, GKFP and
SFC are run from the same 5 random initial partitions for a given split and number of rules, and keep the run with
the best training objective (gkfp.N_START = 5; the clustering objective, or the log-likelihood for SFC). Sensitivity analyses: refitting on
training + validation data (same run), and selection by 5-fold cross-validation with refitting (run_cv.py).

## Files
- `pfcgk/gkfp.py`: vectorized port of the authors' R code (GKFP1_NEW.R) and the corrected PFC
  (membership functions from the cluster covariance, ideal-region consequents, rule weights, pruning on rule support).
  `legacy_fuzeval` / `legacy_prelevant` reproduce the original R inference and are used only for validation.
- `pfcgk/models.py`: SFC (Abonyi & Szeifert, 2003), Chi-FRBCS (Chi et al., 1996; penalized certainty factors), KNN/SVM/DT wrappers.
- `pfcgk/data.py`: loads the data files of the authors' repository (`data/`), with the corrections listed in the reply
  (CTG leaked label removed, constant attributes removed, original attributes for Liver and Vertebral,
  stratified subsets of 2000 examples for the five largest data sets, seed 2026).
- `pfcgk/protocol.py`: stratified splits, standardization, Fisher scores, metrics (accuracy, Brier, log-loss, ECE).
- `pfcgk/run_experiment.py`: shared model definitions (`prep`, `variants`, `evaluate`, seeds) and the first-round
  hold-out experiment (selection on a single validation set), kept as the sensitivity analysis of Table S5.
- `pfcgk/run_holdout3.py`: main experiment (hold-out tuning with the final grids and five-start clustering; test as fitted and after refitting). `run_holdout2.py`: the same with single-start clustering.
- `pfcgk/run_cv.py`, `extend_cv.py`: sensitivity analysis with 5-fold CV tuning and refitting (Table S6).
- `pfcgk/make_report_ho.py`, `make_supp_ho.py`, `interpret_ho.py`, `fig2_tradeoff_ho.py`: tables, key numbers, supplementary tables, transparency measures, GK/GKFP stability and Fig. 2 for the hold-out protocol.
- `pfcgk/full_cov.py`, `prob_baselines.py`, `cv_nll.py`: additional checks (full-covariance variants; baselines with probability smoothing tuned by log-loss; PFC tuned by log-loss), not reported in the paper.
- `pfcgk/analyze.py`, `make_report_cv.py`, `make_supp_cv.py`: statistics (Friedman/Iman-Davenport, Nemenyi,
  Wilcoxon-Holm), Tables 2-4, key numbers and supplementary Tables S1-S8.
- `pfcgk/interpret.py`, `interpret_cv.py`: semantic measures of the tested models; GK vs GKFP stability, conditioning, prototype spread.
- `pfcgk/stability_mf.py`: membership-function coverage and overlap of GK vs GKFP (Sec. 5.2).
- `pfcgk/select_example.py`, `example_case.py`: choice of the interpretability example by the stated criteria; Table 5 and Fig. 3.
- `pfcgk/figures.py` (`fig_gkfp`, `fig_tradeoff_cv`), `tab_data.py`: Figures 1-2 and Table 1.
- `pfcgk/make_report.py`, `make_tables2.py`, `example_wine.py`, `verify_numbers.py`: first-round (hold-out) report, kept for reference.
- `validation_against_R/`: runs the original R functions and the Python port from the same initial partition
  (prototypes and memberships agree to about 1e-15; identical predictions).
- `results/holdout3/*.pkl`: per-run results of the main experiment (validation scores of every configuration, selections, test metrics as fitted and after refitting); `results/holdout2/`: single-start version.
- `results/cv/*.pkl`: per-run results of the 5-fold CV sensitivity analysis.
- `results/report_ho3/`, `results/interp_ho3/`: tables, key numbers, transparency and stability outputs used in the paper.
- `results/full_cov/`, `results/prob_baselines/`, `results/cv_nll/`: results of the additional checks.

## Reproduce
```
cd pfcgk
python run_holdout3.py ../results/holdout3         # about 90 min on 2 cores
python run_cv.py ../results/cv                     # CV sensitivity analysis (several hours)
python make_report_ho.py ../results/holdout3 ../results/report_ho3 ../results/cv
python make_supp_ho.py ../results/holdout3 ../results/cv supp_tables.tex
python interpret_ho.py ../results/holdout3 ../results/interp_ho3
python select_example.py ../results/holdout3 ../results/interp_ho3/semantic.csv
PROTOCOL=holdout python example_case.py ../results/holdout3 ../figs Wine 9
python fig2_tradeoff_ho.py ../results/holdout3 ../results/report_ho3/key_numbers.json ../figs/fig_tradeoff.pdf
python figures.py ../figs                          # Fig. 1
```
The data set registry names "Adult.txt" as Australian, "Monk.txt" as Monk3 (MONK-3), "WBC.txt" as WDBC and
"WDVG.txt" as Waveform; see the reply to the reviewers.
