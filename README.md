# Microemulsion Phase-Class Prediction — Reproducibility Package for JADS #1703

This repository accompanies the revised manuscript **“Prediction of Microemulsion Phase Classes from Formulation Variables Using Machine Learning and Feature Importance.”** It contains the study dataset, executable analysis, reviewer-requested supplementary analyses, and utilities for generating and checking manuscript tables, figures, and submission documents.

The prediction target consists of **three recorded visual formulation categories**. Independent thermodynamic confirmation and complete experimental metadata are unavailable. The results support a computational proof of concept and an assessment of evaluation sensitivity; they do not establish validated thermodynamic phase classification or prospective performance on new formulations.

Navigate to [reproduction instructions](#2-reproduce-the-analysis), [the primary protocol](#4-primary-evaluation-protocol), [reference results](#7-reference-results-and-their-interpretation), [reviewer-comment coverage](#9-coverage-of-editorial-and-reviewer-comments), or [chemical limitations](#12-chemical-and-experimental-limits).

## 1. Guide for reviewers

| Review objective | File or directory |
|---|---|
| Read the analysis protocol and reproduction instructions | This README |
| Inspect raw data and variable definitions | [data/raw_dataset.csv](data/raw_dataset.csv), [data/data_dictionary.csv](data/data_dictionary.csv) |
| Inspect the primary analysis | [src/reproducible_microemulsion_workflow.py](src/reproducible_microemulsion_workflow.py) |
| Inspect additional reviewer analyses | [src/reviewer_revision_analysis.py](src/reviewer_revision_analysis.py) |
| Trace every editorial/reviewer concern | [reference/reviewer_coverage.csv](reference/reviewer_coverage.csv) and `outputs/tables/reviewer_comment_coverage.csv` |
| Inspect the eight article tables and five article figures | `outputs/manuscript/tables/` and `outputs/manuscript/figures/` |
| Read synchronized manuscript and response copies | `outputs/submission/` |
| Inspect numerical and document checks | `outputs/audit/comprehensive_audit.json`, `outputs/audit/comprehensive_checks.csv` |
| Read the audit report | `outputs/audit/AUDIT_REPORT.html` |
| Inspect input, source, and output hashes | `outputs/json/artifact_manifest.json` |

**Generated paths describe the output of a completed run.** Some generated files may be absent in a fresh checkout or after output cleanup. Run the workflow to regenerate them. Manuscript synchronization additionally requires the three Word source documents described in Section 11. An existing audit report is evidence for its recorded run and files; it is not a fresh verification of files subsequently changed or removed.

Abbreviations used below: **CV**, cross-validation; **OOF**, out-of-fold; **SD**, sample standard deviation; **DT**, decision tree; **SVM**, support vector machine; **KNN**, k-nearest neighbors; **HLB**, hydrophilic–lipophilic balance; **SMOTE**, Synthetic Minority Over-sampling Technique; **SHAP**, SHapley Additive exPlanations.

## 2. Reproduce the analysis

### 2.1 Requirements

- **Python 3.12**. The recorded reference run used Python **3.12.3** on Windows 11.
- The exact Python package versions listed in [requirements.txt](requirements.txt).
- Internet access for first-time dependency installation, unless the pinned packages are already installed in the project environment.
- **Desktop Microsoft Word on Windows** for automatic DOCX-to-PDF rendering by the Windows launcher. Word is not required to fit models or generate CSV and PNG outputs.
- The supplied manuscript documents if synchronized submission copies are to be regenerated.

The launchers create a local `.venv` environment and check package versions before analysis. Dependencies are installed in that environment. The Windows launcher also checks the Python major and minor version.

### 2.2 Windows: complete launcher

Open a terminal in the repository directory and run:

```powershell
.\run.bat
```

Alternatively, double-click `run.bat`. On first use, the launcher creates `.venv` and installs the pinned requirements when needed.

To reuse a prepared environment without attempting dependency installation:

```powershell
.\run.ps1 -SkipInstall
```

To specify a Python executable when creating the environment:

```powershell
.\run.ps1 -PythonPath 'C:\path\to\Python312\python.exe'
```

The analysis includes 5,000 bootstrap resamples, 50 alternative train/holdout splits, Kernel SHAP calculations, 50 proxy-group validation folds, and 600-dpi figure generation. Runtime depends on the machine and may take several minutes or longer.

When Word templates are available, the workflow also builds synchronized DOCX files. The Windows launcher renders them through Microsoft Word, runs the document/output audit, refreshes the artifact manifest, verifies results, and builds the audit report and ZIP package. Wait for **`Complete.`**. An analysis, rendering, or verification failure produces an error and a nonzero exit status.

### 2.3 Linux/macOS: computational workflow

With Python 3.12 installed, run:

```bash
bash run.sh
```

The shell launcher prepares the pinned environment and executes the Python workflow. It does not perform Windows Microsoft Word rendering or the Windows launcher's final PDF/report/archive sequence. DOCX synchronization can still run when its source documents are available.

### 2.4 Direct Python execution and separate output folders

From the repository directory on Windows:

```powershell
.\.venv\Scripts\python.exe src\reproducible_microemulsion_workflow.py
```

To write a new run to a separate folder:

```powershell
.\run.ps1 -SkipInstall -Output '.\outputs_reproduction'
```

For the computational workflow on Linux/macOS:

```bash
bash run.sh --output ./outputs_reproduction
```

The Python entry point accepts `--data` and `--output`; the Windows launcher accepts `-Data` and `-Output`. Default data and output paths are resolved relative to the repository. Overrides do not disable scientific checks: a replacement dataset that changes the study results is expected to fail the frozen manuscript-claim audit. This package reproduces this study rather than benchmarking arbitrary replacement datasets.

A separate output folder also needs access to Word templates if submission documents are required. Existing submission copies in the default output folder are not automatically copied into a different output folder.

## 3. Data provenance, variables, and cleaning

### 3.1 Canonical input

The analysis reads [data/raw_dataset.csv](data/raw_dataset.csv), the canonical modeling input. The supplied Excel workbook contains figure-source tables and earlier result sheets; it is not the training dataset.

Cleaning standardizes column names, maps the original `FASA` target to `phase`, handles configured invalid-value tokens, removes exact duplicate records, converts the selected variables to numerical values, and excludes records with invalid or missing required values. The implementation also rejects non-finite predictors, non-integer class labels, and conflicting labels for identical predictor combinations.

The raw CSV is preserved. The run-generated cleaned dataset is written to `outputs/tables/cleaned_dataset_used_for_modeling.csv`.

| Dataset stage | Total | Phase 1 | Phase 2 | Phase 3 |
|---|---:|---:|---:|---:|
| Raw records | 212 | — | — | — |
| Cleaned records after removing six exact duplicates | 206 | 107 | 67 | 32 |
| Original training partition | 164 | 85 | 53 | 26 |
| Fixed internal holdout | 42 | 22 | 14 | 6 |

### 3.2 Model variables

| Model column | Meaning | Unit/representation | Observed marginal range |
|---|---|---|---|
| `Oil (mPa.s)` | Oil viscosity descriptor | mPa·s | 3.7–247 |
| `Oil Amount (g)` | Recorded oil mass | g | 7.25–8.85 |
| `Surfactant (HLB)` | Surfactant hydrophilic–lipophilic balance | Dimensionless | 4.3–19.8 |
| `Surfactant Amount (g)` | Recorded surfactant mass | g | 1.625–3.750 |
| `Water-phase potential (V)` | Original recorded water-phase potential descriptor | V | −0.440–0.456 |
| `Water Phase Amount (g)` | Recorded water-phase mass | g | 0.600–0.800 |
| `Co-Surfactant (Ratio)` | Recorded co-surfactant ratio | Ratio | 0–2 |
| `phase` | Recorded visual target category | Integer label: 1, 2, or 3 | Three categories |

The precise identity, reference condition, measurement instrument, protocol, and timing of the water-phase potential are not established by the available records. The code retains its recorded numerical meaning and separately evaluates omission of the descriptor.

These ranges describe marginal coverage. They do not establish a validated joint formulation domain, and combinations lying within every individual range may still be unsupported.

## 4. Primary evaluation protocol

### 4.1 Partitioning and preprocessing

1. Clean the data before partitioning, including removal of exact duplicates.
2. Create a stratified **80:20 training/internal-holdout split**, using `random_state=42`.
3. Generate one shuffled stratified **five-fold** partition of the 164 training observations, using `random_state=42`. Reuse those folds for the nine original configurations.
4. Fit each configuration's preprocessing and estimator using only the training portion of each fold. Apply fitted preprocessing to its validation portion.
5. Select the original model using training-only cross-validation metrics, refit it on the full original training partition, and evaluate the fixed internal holdout.

For configurations using scaling and oversampling, the pipeline order is:

```text
Training-fold StandardScaler -> training-fold SMOTE -> classifier
```

The scaler is fitted before synthetic neighbors are constructed. SMOTE uses `random_state=42` and a target of three neighbors, reduced when necessary to the smallest training-fold class count minus one. A class with fewer than two training observations is rejected. Validation and holdout observations are never oversampled.

Scaling is relevant even for a decision tree when it changes distances used by SMOTE. The tree itself does not require standardized predictor scales.

### 4.2 Nine original configurations

| No. | Estimator | Scaling | SMOTE | Main fixed settings |
|---|---|---|---|---|
| 1 | Linear support vector classifier | No | No | `C=1.0`, `gamma='scale'` |
| 2 | Linear support vector classifier | No | Yes | `C=1.0`, `gamma='scale'` |
| 3 | Linear support vector classifier | Yes | Yes | `C=1.0`, `gamma='scale'` |
| 4 | Radial-basis-function support vector classifier | Yes | Yes | `C=1.0`, `gamma='scale'` |
| 5 | Polynomial support vector classifier | Yes | Yes | `C=1.0`, `gamma='scale'`, `degree=3` |
| 6 | Sigmoid support vector classifier | Yes | Yes | `C=1.0`, `gamma='scale'` |
| 7 | K-nearest neighbors | Yes | Yes | Five neighbors, Minkowski distance, `p=2`, uniform weights |
| 8 | Gaussian naive Bayes | Yes | Yes | `var_smoothing=1e-9` |
| 9 | Decision tree | Yes | Yes | Gini criterion, `max_depth=10`, `min_samples_split=2`, `min_samples_leaf=1` |

All support vector classifier configurations use `probability=True` and `random_state=42`. The original tree uses `random_state=42` and `ccp_alpha=0.0`; no nonzero cost-complexity pruning is applied to the selected configuration. Complete estimator parameters are saved in `outputs/json/model_configurations.json`.

These are predefined baseline configurations. They were not selected through an exhaustive hyperparameter search. Classifier rankings are conditional on these settings.

### 4.3 Selection criteria and metric definitions

The original selection criterion is mean training cross-validation accuracy, with macro F1, macro precision, and macro recall as successive tie-breakers. The selected original configuration is **Decision Tree + scaling + SMOTE, maximum depth 10**.

A metric-sensitivity audit confirms that the same original configuration ranks first among the nine under mean macro F1 and balanced accuracy. Supplementary comparisons emphasize macro F1, balanced accuracy, and Phase 3 recall because of imbalance; they do not retrospectively replace the original selected model.

Accuracy is the proportion of correct predictions. Macro precision, recall, and F1 are unweighted averages of the corresponding class-specific metrics. Balanced accuracy is the mean class-specific recall. Unless a point estimate or interval is explicitly identified, **mean ± SD denotes the mean and sample standard deviation across validation folds**, not an external-population confidence interval.

### 4.4 Holdout policy and analysis scope

The fixed 42-record holdout is excluded from primary preprocessing fitting, SMOTE, model selection, training cross-validation, feature ranking, and SHAP background construction.

The original workflow also generates alternative-model and feature-subset holdout comparisons after the original training-only selection. These are **descriptive post hoc outputs**. Because the holdout has been examined, it is not a pristine test set for subsequent model development. New reviewer-requested classifier comparisons use only the original 164-record training partition and make no new fixed-holdout performance claim.

The separate 50-seed split-sensitivity analysis repartitions all 206 cleaned observations. It is distinct from the original fixed-holdout evaluation, is not used for selection, and should not be described as repeated training cross-validation or independent external validation. The executed sequence is recorded in `outputs/json/run_metadata.json`.

## 5. Feature ranking and interpretation

Six feature rankings are reproduced:

| Method | Fitting and interpretation scope |
|---|---|
| Mutual information | Computed once on the complete original training partition |
| LinearSVC with L1 regularization | Training-set-only standardization; mean absolute coefficients across classes |
| LinearSVC with L2 regularization | Training-set-only standardization; mean absolute coefficients across classes |
| SHAP for the original decision tree | Five fixed training-fold models; validation-fold observations explained with TreeExplainer |
| SHAP for baseline linear SVM with SMOTE | Same folds; training-fold backgrounds and validation-fold observations; KernelExplainer |
| SHAP for baseline linear SVM without SMOTE | Same folds; training-fold backgrounds and validation-fold observations; KernelExplainer |

LinearSVC uses `C=1.0`, `max_iter=5000`, and `random_state=42`; L1 uses `dual=False`, and L2 uses `dual=True`. The fold-based SHAP rankings explain up to 20 sampled validation-fold observations per model and fold. KernelExplainer uses up to 40 sampled training-fold background observations and `nsamples=100`. Fold results are aggregated into global mean absolute importance scores.

The top six predictors from each ranking are evaluated using the same five training folds. Ranking is not recomputed in an additional outer validation loop. These reduced-feature results are therefore **non-nested, descriptive comparisons**, not unbiased estimates from nested feature selection, and are not used to replace the primary full-feature model.

A separate class-specific HLB analysis explains every original training observation once, when it belongs to a validation fold. Figure 5 contains all 164 out-of-fold observations at ten discrete HLB levels, with counts of 4–80 observations per level. Red markers and bars represent the mean and **sample SD**. The positions are categorical observed levels; the display is not a continuous dose-response trajectory, and its error bars are not confidence intervals.

Pairwise Spearman correlations and tie-corrected Kendall concordance summarize agreement across the six rankings. The methods share data and are correlated; agreement is descriptive evidence of recurring predictive associations, not independent experimental confirmation or proof of causality.

## 6. Supplementary analyses requested by reviewers

### 6.1 Original training-fold comparisons: Table 7

All 12 configurations below reuse the original five training folds. Preprocessing is fitted separately within each fold.

| Configuration | Purpose and main settings |
|---|---|
| DT raw | Depth-10 tree without scaling or SMOTE |
| DT scaling | Isolate scaling without oversampling |
| DT SMOTE | Oversampling in the original numerical feature space |
| DT scaling+SMOTE | Reproduce the originally selected configuration |
| DT class weighting | Depth-10 tree with `class_weight='balanced'`, without SMOTE |
| DT shallow | Maximum depth 3, without SMOTE |
| Random forest | 200 trees, maximum depth 10, balanced class weights |
| Gradient boosting | 100 estimators, maximum depth 3, learning rate 0.1 |
| Logistic L2 | Standardized logistic regression, `C=1.0`, balanced class weights |
| Majority baseline | Most-frequent-class prediction |
| DT omit potential | Original scaled/SMOTE tree with water-phase potential removed |
| DT normalized masses | Original scaled/SMOTE tree with three recorded masses divided by their subtotal |

Class weighting provides a non-synthetic alternative to SMOTE. Adaptive synthetic sampling is not implemented or claimed. Ensemble and regularized-baseline results are exploratory comparisons under the stated settings, rather than a new optimized model-selection exercise.

Primary evidence: `outputs/tables/reviewer_table7_training_cv.csv`, `reviewer_training_cv_fold_results.csv`, `reviewer_training_cv_assignments.csv`, and `reviewer_training_cv_predictions.csv`. The last three filenames also refer to `outputs/tables/`. Full supplementary parameters are recorded in `outputs/json/reviewer_analysis_metadata.json`.

### 6.2 Repeated proxy-group validation: Table 8

A proxy group is defined by the exact tuple:

```text
(oil viscosity, surfactant HLB, co-surfactant ratio)
```

Group IDs are assigned in first-appearance order on the complete cleaned dataset before partitioning, using `pd.factorize(..., sort=False)`. There are **94** proxy groups in the cleaned data, **81** represented in the original training partition, and **16** crossing the original training/holdout boundary.

Eight supplementary configurations are evaluated on the original training partition using **10 repetitions × 5 stratified group folds**, with seeds 1–10. Each of the 50 validation folds contains all three classes, and no proxy group is shared between its training and validation portions. Within-fold classifier ranks and their variability are also saved.

The implementation uses the original pinned scikit-learn **1.4.2** estimator environment. The `group_splits_18_compatible` function reproduces the corrected group-shuffle mapping associated with scikit-learn 1.8.0 through seeded group-ID remapping and the public unshuffled `StratifiedGroupKFold` splitter. It does not require installing scikit-learn 1.8.0 in a second environment. Group-ID order and seeds are part of the reproduction protocol; partitions are not searched for favorable scores.

These descriptor groups are **not verified experimental batches or formulation series**. Repeated proxy-group folds overlap across repetitions and are not independent external tests. Differences from row-level validation cannot be attributed exclusively to true batch dependence.

Evidence: `proxy_group_membership.csv`, `reviewer_group_cv_assignments.csv`, `reviewer_group_cv_predictions.csv`, `reviewer_table8_proxy_group_cv.csv`, and `reviewer_group_model_rank_variability.csv`, all under `outputs/tables/`.

### 6.3 Uncertainty and robustness

| Analysis | Design and interpretation | Main files under `outputs/tables/` |
|---|---|---|
| Stratified holdout bootstrap | 5,000 within-class resamples, seed 42; percentile 95% intervals with fixed class supports | `holdout_bootstrap_ci_stratified.csv` |
| Exact class-wise recall intervals | Clopper–Pearson 95% binomial intervals conditional on the fixed model and independent Bernoulli outcomes | `holdout_classwise_exact_intervals.csv` |
| One-versus-rest confusion counts | True/false positives and negatives for each class | `holdout_classwise_exact_intervals.csv` |
| Alternative class priors | Hypothetical accuracy after reweighting class recalls while holding those recalls constant | `class_prior_sensitivity.csv` |
| Split sensitivity | 50 stratified 80:20 splits, seeds 1–50; fixed Decision Tree, KNN, and RBF-SVM configurations | `train_test_split_sensitivity_50seeds_raw.csv`, `train_test_split_sensitivity_50seeds_summary.csv` |
| SMOTE sensitivity | With/without-SMOTE comparisons and training-fold marginal-range checks | `smote_sensitivity_with_without.csv`, `smote_feature_range_summary.csv` |
| Tree complexity | Maximum depths 3, 5, 7, 10, and unrestricted; structure summaries and terminal-node counts | `decision_tree_max_depth_sensitivity.csv`, `selected_decision_tree_structure_summary.csv` |
| Learning curve | Training-size sensitivity using the depth-10 configuration | `decision_tree_learning_curve.csv` |
| Composition sensitivity | Normalize the three available masses by their subtotal; compare predictions and mutual-information ranks | `training_partial_mass_normalized.csv`, `composition_mi_rank_sensitivity.csv` |
| Descriptor coverage and dependence | Observed marginal ranges and pairwise Spearman correlations | `predictor_observed_ranges.csv`, `predictor_spearman_correlations.csv` |

Bootstrap and exact intervals do not account for all batch dependence or model-selection uncertainty. Prior-reweighting scenarios are hypothetical, not measured performance under a new population. Compliance of synthetic observations with individual marginal ranges does not establish multivariate chemical feasibility.

In this dataset, the depth-10 and unrestricted trees both reach fitted depth 10 and 18 leaves. Their identical results mean that the explicit depth setting is a reproducibility constraint here, rather than evidence of reduced fitted complexity relative to the unrestricted tree.

## 7. Reference results and their interpretation

### 7.1 Originally selected decision tree

| Metric | Five-fold training CV, mean ± sample SD | Fixed internal holdout |
|---|---:|---:|
| Accuracy | 0.9085 ± 0.0479 | 0.8095 |
| Macro precision | 0.9134 ± 0.0592 | 0.8660 |
| Macro recall / balanced accuracy | 0.8741 ± 0.0563 | 0.6681 |
| Macro F1 | 0.8853 ± 0.0500 | 0.6647 |

The holdout confusion matrix contains counts, with actual classes in rows and predicted classes in columns:

| Actual class | Predicted Phase 1 | Predicted Phase 2 | Predicted Phase 3 | Support |
|---|---:|---:|---:|---:|
| Phase 1 | 20 | 2 | 0 | 22 |
| Phase 2 | 1 | 13 | 0 | 14 |
| Phase 3 | 3 | 2 | 1 | 6 |

| Actual class | Precision | Recall | F1 | Exact 95% recall interval |
|---|---:|---:|---:|---|
| Phase 1 | 0.8333 | 0.9091 | 0.8696 | 0.7084–0.9888 |
| Phase 2 | 0.7647 | 0.9286 | 0.8387 | 0.6613–0.9982 |
| Phase 3 | 1.0000 | 0.1667 | 0.2857 | 0.0042–0.6412 |

Phase 3 precision of 1.0000 is based on **one predicted positive**, while five of its six actual holdout observations are missed. It must not be interpreted as reliable minority-class identification. The Phase 3 stratified-bootstrap recall interval is **0.0000–0.5000**. The decline in macro F1 and wide uncertainty limit practical interpretation of overall accuracy.

### 7.2 Selected supplementary findings

| Quantity | Reference result | Scope |
|---|---:|---|
| Gradient boosting macro F1 | 0.9124 | Original five training folds |
| Class-weighted tree macro F1 | 0.8988 | Original five training folds |
| Tree macro F1 without water-phase potential | 0.7995 | Original five training folds |
| Tree macro F1 with partially normalized masses | 0.8794 | Original five training folds |
| Original scaled/SMOTE tree macro F1 | 0.7667 ± 0.1576 | 50 proxy-group validation folds |
| Gradient boosting macro F1 | 0.8271 ± 0.1263 | 50 proxy-group validation folds |
| Decision tree Phase 3 recall range | 0.1667–1.0000 | 50 alternative train/holdout splits |
| Pairwise feature-ranking Spearman correlations | 0.3929–1.0000 | Six reproduced rankings |
| Kendall concordance, W | 0.7202 | Six reproduced rankings |
| Mutual-information rank correlation before/after partial mass normalization | 0.8214 | Original training partition |
| Hypothetical accuracy with equal class priors | 0.6681 | Constant class-specific holdout recalls |
| Hypothetical accuracy with 50% Phase 3 and 25% each other class | 0.5427 | Constant class-specific holdout recalls |

These figures identify evaluation and representation sensitivity. They do not establish statistically significant superiority, a causal descriptor effect, confirmed information leakage, or generalization to independently prepared formulations.

## 8. Trace manuscript tables and figures to computed outputs

The publication builder, [src/publication_outputs.py](src/publication_outputs.py), reads computed results and produces article-formatted CSV tables and PNG figures. Expected publication files are generated under `outputs/manuscript/`.

### 8.1 Article tables

| Manuscript table | Generated file | Content / main underlying source |
|---|---|---|
| Table 1 | `outputs/manuscript/tables/table_1.csv` | Predictor definitions, units, and recorded target representation |
| Table 2 | `outputs/manuscript/tables/table_2.csv` | Nine original configurations; `outputs/json/model_configurations.json` |
| Table 3 | `outputs/manuscript/tables/table_3.csv` | Training-only five-fold results; `cv_model_summary_training_only.csv` |
| Table 4 | `outputs/manuscript/tables/table_4.csv` | Selected-model holdout metrics and stratified-bootstrap intervals; `holdout_bootstrap_ci_stratified.csv` |
| Table 5 | `outputs/manuscript/tables/table_5.csv` | Six highest-ranked predictors for each of six methods; `feature_importance_*.csv` |
| Table 6 | `outputs/manuscript/tables/table_6.csv` | SMOTE and split-sensitivity results; `smote_sensitivity_with_without.csv`, `reviewer_table7_training_cv.csv`, `train_test_split_sensitivity_50seeds_summary.csv` |
| Table 7 | `outputs/manuscript/tables/table_7.csv` | Additional original-training-fold comparisons; `reviewer_table7_training_cv.csv` |
| Table 8 | `outputs/manuscript/tables/table_8.csv` | Repeated training-only proxy-group comparisons; `reviewer_table8_proxy_group_cv.csv` |

Underlying CSV filenames without directory prefixes in this table refer to `outputs/tables/`. Table 6 explicitly supplies Phase 3 cross-validation recall from the same training folds, replacing blank entries in the supplied manuscript table.

### 8.2 Article figures

| Manuscript figure | Generated file under `outputs/manuscript/figures/` | Interpretation |
|---|---|---|
| Figure 1 | `figure_1_workflow.png` | Training/holdout separation, fold-specific preprocessing, primary selection, and supplementary scope |
| Figure 2 | `figure_2_training_cv.png` | Mean accuracy with sample-SD error bars across the five original training folds |
| Figure 3 | `figure_3_holdout_confusion.png` | Complete 3×3 selected-model holdout count matrix and class supports |
| Figure 4 | `figure_4_feature_rankings.png` | Six ranking panels with method-specific score units |
| Figure 5 | `figure_5_hlb_oof.png` | Class-specific out-of-fold HLB contributions, discrete levels, counts, means, and sample SDs |

Additional diagnostic figures are saved in `outputs/figures/`. Figures are saved at 600 dpi. A single ranking-score scale should not be assumed across mutual information, coefficient magnitude, and SHAP panels. `outputs/manuscript/publication_manifest.json` indexes the publication artifacts.

## 9. Coverage of editorial and reviewer comments

The full matrix in [reference/reviewer_coverage.csv](reference/reviewer_coverage.csv) records source-review PDF page numbers, response locators, manuscript sections, computational evidence, and the status of each of **23 concerns**: one editorial concern and 22 reviewer concerns. The table below is a navigation summary.

Identifiers such as `R2-5` mean Reviewer 2, Concern 5. A limitation response means that the request is answered transparently; it does not imply that missing measurements or additional chemical experiments have been supplied.

| Concern | Requested clarification or analysis | Response and evidence |
|---|---|---|
| Editor-1 | Abstract, contribution, interpretation, and presentation | Revised 272-word abstract; synchronized Tables 1–8 and Figures 1–5; explicit contribution and interpretation limits |
| R1-1 | Label criteria, observation/equilibration, repetitions, and raters | Recorded visual categories retained; unavailable protocols and agreement disclosed; no thermodynamic or Winsor mapping |
| R1-2 | Minority uncertainty and class composition | Bootstrap/exact intervals, 50-seed split sensitivity, and illustrative prior reweighting |
| R1-3 | CV/holdout gap and imbalance alternatives | Phase 3 failure analysis; class weighting and proxy-group sensitivity; Tables 7–8 |
| R1-4 | Separate scaling/SMOTE and disclose settings | Four tree preprocessing ablations, fixed-parameter disclosure, and saved configurations |
| R1-5 | Chemical metadata, composition dependence, and SHAP | Ranges/correlations, partial mass normalization, discrete HLB observations, and chemical-information limits |
| R1-6 | Holdout use, experimental reproducibility, and external testing | Post hoc outputs identified; additional classifiers restricted to original training data; unavailable external experiments disclosed |
| R2-1 | Research gap relative to prior studies | Revised introduction, abstract, and conclusion distinguish recorded-category prediction and evaluation sensitivity |
| R2-2 | Experimental phase-label criteria | Unavailable classification, blinding, and agreement details acknowledged |
| R2-3 | Random forest and gradient boosting | Both ensembles evaluated in original training folds and repeated proxy-group folds |
| R2-4 | Macro F1 / balanced accuracy | Original metric-winner audit; minority-sensitive supplementary metrics |
| R2-5 | Water-phase-potential ablation | Omission experiment in both validation designs; timing uncertainty retained |
| R2-6 | Alternatives to synthetic oversampling | Balanced class-weighted tree and physical-feasibility limits of SMOTE |
| R2-7 | Quantify ranking consistency | Pairwise Spearman coefficients and tie-corrected Kendall W |
| R2-8 | HLB observations and uncertainty | Revised Figure 5: OOF observations, counts, mean, and sample SD at each level |
| R2-9 | Remove template instructions and improve presentation | Corrected table notation/precision, captions, method numbering, labels, and SD error bars |
| R3-1 | Class-wise confusion counts and uncertainty | Full matrix, class metrics, one-versus-rest counts, bootstrap and exact intervals |
| R3-2 | Label assignment, blinding, and rater agreement | Label-reliability limitations; no inferred experimental procedures |
| R3-3 | Batch identifiers and group-held-out evaluation | Descriptor proxy groups and 10×5-fold sensitivity; true batch IDs unavailable |
| R3-4 | Fold preprocessing, SMOTE, and primary selection | Fold-specific pipelines, saved assignments/predictions, holdout policy, and software details |
| R3-5 | Simpler baselines and grouped classifier ranks | Majority, logistic, shallow tree, and rank variability; validated physical phase diagram unavailable |
| R3-6 | Ranges, composition, and reparameterization | Marginal ranges, correlations, partial mass closure, and rank/model sensitivity |
| R3-7 | Prospective/series validation and valid domain | No unavailable external experiments claimed; marginal ranges distinguished from a validated joint domain |

## 10. Verification, provenance, and the recorded audit

### 10.1 Independent checks

Verification utilities check record and class counts, original model selection, complete out-of-fold prediction coverage, group separation, exclusion of fixed-holdout observations from additional classifier experiments, reconstruction of metrics from saved predictions, partial mass closure, and HLB counts.

The comprehensive audit also reads CSV files and images, reconciles fold and summary metrics, compares Word table cells with publication CSVs, checks the identities of embedded figure files, and inspects response coverage and stated information limits. PDF text checks and visual inspection are recorded separately; successful numerical parsing alone does not verify page layout.

### 10.2 Frozen numerical references

- `reference/revision_claims.json` stores an attributed snapshot of **171 numerical manuscript claims**, including Tables 7–8 and supporting results, together with the source-document hash.
- `outputs/tables/revision_claim_comparison.csv` compares those claims with calculated results at the manuscript's four-decimal precision.
- `reference/workbook_figure_claims.json` stores workbook references. `outputs/tables/source_workbook_figure_comparison.csv` compares **18 Figure 2 values and 42 Figure 4 scores**.
- The supplied workbook's `Full Feature Model Performance` and `Sheet1` tabs contain earlier results; `Fig 2` and `Fig 4` provide the 60 values relevant to this revision audit.

Reference snapshots are used after computation for comparison. They are not used to train models, replace predictions, or force scores to match. Source-document typographical errors are corrected using computed outputs, rather than propagated into synchronized tables.

### 10.3 Recorded completed audit

The completed audit and visual-review records from **6 December 2026** report:

| Check | Recorded result |
|---|---|
| Comprehensive cross-checks, including comparison with a clean-output run | 405 passed; 0 failed |
| CSV tables read | 87, including eight publication tables |
| PNG figures decoded | 33, including five publication figures |
| Frozen manuscript numerical claims | 171/171 matched |
| Relevant workbook figure values | 60/60 matched |
| Editorial/reviewer concerns traced | 23 |
| Submission documents checked | Three DOCX documents |
| Rendered pages visually inspected | 46: 20 clean-manuscript, 20 highlighted-manuscript, and six response pages |
| Targeted scientific-safety unit tests | Six passed |
| Dependency consistency | No broken requirements reported |

These are recorded results for that completed package, rather than a guarantee about every later execution or the current presence of all generated files. A normal rerun without the separate baseline comparison can report a different number of comprehensive checks. Inspect each new run's status and failure details.

`outputs/json/artifact_manifest.json` contains SHA-256 hashes of tracked analysis inputs, source files, and generated scientific/submission artifacts. Verification fails if a tracked file changes or is removed after manifest creation. Timing columns may differ across machines and executions; scientific reproduction is assessed using partitions, predictions, and numerical results rather than identical training times.

The visual record, `outputs/audit/visual_review.json`, is tied to the hashes of reviewed files. Regenerated or edited documents may require a new visual inspection. An old visual-review record must not be applied to changed files without checking those hashes.

### 10.4 Run checks independently

After generating a complete output directory, run these commands from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\check_environment.py
.\.venv\Scripts\python.exe scripts\verify_outputs.py --output outputs
.\.venv\Scripts\python.exe scripts\comprehensive_audit.py --output outputs
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

For comparison against a separately generated baseline, use its actual path:

```powershell
.\.venv\Scripts\python.exe scripts\comprehensive_audit.py --output outputs --baseline outputs_reproduction
```

The six targeted unit tests cover rejection of non-finite inputs, non-integer labels, singleton-minority SMOTE, and proxy-group leakage, together with known-confusion interval/prior calculations and partial-mass normalization behavior.

## 11. Manuscript synchronization and submission artifacts

### 11.1 Required Word templates

By default, synchronization looks for these three files in the repository's parent directory:

```text
JADS_1703_Revised_Manuscript_Clean.docx
JADS_1703_Revised_Manuscript_Highlighted.docx
JADS_1703_Response_to_Reviewers.docx
```

If a complete set is unavailable there, it can use an existing complete set in the active output directory's `submission/` folder. If neither complete set exists, the main workflow generates computational/publication outputs but skips automatic document synchronization. Python dependencies alone do not recreate the supplied journal template or response letter.

After numerical outputs have been generated, a different template directory can be specified explicitly:

```powershell
.\.venv\Scripts\python.exe scripts\build_submission_package.py --source-dir 'C:\path\to\source_documents' --output outputs
```

The original documents are read-only source inputs. Corrected copies are saved under `outputs/submission/`, with the same three filenames. The Windows launcher exports corresponding PDFs when those DOCX files are available. Use the synchronized copies for submission after reviewing them.

### 11.2 Synchronization details

The document builder fills all eight manuscript tables from publication CSVs and replaces all five article figures with generated publication PNG files. It reconciles software and preprocessing descriptions with the executed implementation, numbers methods subsections **3.1–3.7** to match response locators, and preserves explicit chemical limitations.

Presentation corrections include the Table 3 decision-tree macro precision of **0.9134 ± 0.0592**, missing mean/SD separators, Figure 2 sample-SD error bars, and Figure 5 discrete observed levels. The clean manuscript omits revision highlighting; the highlighted copy marks revisions. Source and output document hashes are stored in `outputs/submission/document_sync_manifest.json`.

Additional submission artifacts are:

- `outputs/submission/chemical_information_limits.txt`: chemical and experimental limitations with reviewer-concern identifiers.
- `outputs/snippets/methods_software_reconciliation.txt`: the reconciled software/methods explanation.
- `outputs/snippets/manuscript_ready_numbers_and_response_text.txt`: generated numerical summaries.
- `outputs/audit/AUDIT_REPORT.html`: a readable audit summary and links to evidence.
- `outputs/JADS_1703_Reproducibility_Package.zip`: a locally generated archive of source, data, pinned requirement specifications, results, documents, and audit evidence. It does not include the installed `.venv` environment.

The supplied manuscript described an additional software environment and a separate custom interpolator. This revision source executes primary and supplementary analyses in the original pinned environment using imbalanced-learn SMOTE and the documented group-split compatibility mapping. Synchronized methods describe that actual implementation.

The external archive URL supplied by the authors is retained as an archive reference. Its contents have not been verified here. The workflow creates local artifacts and does not upload the revision package to Zenodo or submit files to the journal.

## 12. Chemical and experimental limits

| Limitation | Consequence for interpretation |
|---|---|
| Visual category definitions, equilibration/observation protocols, assessor blinding, repeated assessments, and agreement are incomplete | Labels remain recorded categories. Independent thermodynamic confirmation and a mapping to classical Winsor systems are not inferred. |
| Complete component identities, grades, suppliers, salinity, temperature, and sample-level preparation conditions are unavailable | The seven numerical descriptors do not constitute complete molecular or experimental characterization. |
| Water-phase-potential measurement identity and timing are uncertain | Omission tests predictive sensitivity; it does not prove leakage or causality. Prospective use requires confirmed availability before the outcome is observed. |
| Absolute co-surfactant mass is missing | Normalizing oil, surfactant, and water masses by their subtotal produces partial fractions, not full-mixture mass fractions. A validated physical phase diagram cannot be reconstructed from these records. |
| Synthetic observations are numerical interpolations | Range compliance does not establish physical realizability, chemical feasibility, or an experimentally verified class label. |
| Verified batch and formulation-series identifiers are unavailable | Descriptor-defined groups are a sensitivity device, not evidence of batch-independent validation. |
| No new external or prospective experimental observations are available | Computational reproduction does not reproduce the original chemical experiments or establish generalization to independently prepared formulations. |
| Phase 3 has only six fixed-holdout observations, with one correct prediction | Minority performance is uncertain. Synthetic training observations cannot substitute for new Phase 3 measurements. |

Practical screening of new formulations requires standardized experimental preparation and labeling, complete component/protocol metadata, confirmed pre-outcome predictor availability, and validation on independently prepared formulation series. This repository reports available computational evidence and identifies information that remains unavailable.

## 13. Software environment and repository structure

### 13.1 Principal recorded versions

| Component | Recorded version |
|---|---|
| Python | 3.12.3; launchers require Python 3.12 |
| NumPy | 2.0.2 |
| pandas | 2.2.2 |
| scikit-learn | 1.4.2 |
| imbalanced-learn | 0.13.0 |
| SciPy | 1.13.0 |
| Matplotlib | 3.8.4 |
| SHAP | 0.50.0 |
| python-docx | 1.2.0 |
| lxml | 6.1.1 |
| pypdf | 6.10.0 |

All Python dependencies are pinned in `requirements.txt`. Actual installed versions are recorded in `outputs/json/package_versions.json`. Launchers set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` to 1. Explicit random states are fixed where applicable. Exact wall-clock timings, PDF metadata, and document binary hashes need not be identical across platforms or regenerations.

### 13.2 File layout

```text
data/
  raw_dataset.csv                           Canonical raw study input
  data_dictionary.csv                       Variable definitions and limitations
src/
  reproducible_microemulsion_workflow.py     Primary analysis and orchestration
  reviewer_revision_analysis.py             Supplementary reviewer analyses
  publication_outputs.py                    Article Tables 1–8 and Figures 1–5
  revision_claim_audit.py                    Numerical reference and hash checks
reference/
  revision_claims.json                       Attributed manuscript-claim snapshot
  workbook_figure_claims.json                Workbook figure-value snapshot
  reviewer_coverage.csv                      All editorial/reviewer concerns
scripts/
  check_environment.py                      Python/dependency version check
  verify_outputs.py                         Prediction, split, and hash checks
  comprehensive_audit.py                    Cross-artifact and document checks
  build_submission_package.py               Word document synchronization
  render_word.ps1                           Microsoft Word PDF export
  build_audit_report.py                     Audit report and local ZIP archive
  make_review_previews.py                    Internal visual-review previews
  refresh_presentation.py                    Figure regeneration from saved results
  capture_revision_reference.py              Reference-snapshot capture utility
  inspect_reference_sources.py               Reference-document extraction utility
tests/
  test_revision_safety.py                    Targeted scientific-safety checks
outputs/                                    Generated run artifacts
  tables/                                   Cleaned data, folds, predictions, metrics
  figures/                                  Supplementary/diagnostic PNG figures
  json/                                     Parameters, versions, and manifest
  manuscript/tables/                        Article-formatted CSV tables
  manuscript/figures/                       Five article PNG figures
  submission/                               Synchronized DOCX/PDF documents
  snippets/                                 Numerical and methods summaries
  audit/                                    Audit reports and visual-review record
  logs/                                     Completion and verification evidence
README.md                                   Reviewer guide and reproduction protocol
requirements.txt                            Pinned Python dependencies
run.bat / run.ps1 / run.sh                   Execution launchers
```

The reference-capture utility is not a routine reproduction step. Retaining attributed frozen references allows reviewers to compare freshly computed values with supplied revision claims without silently redefining expected results.

## 14. Troubleshooting and expected failure behavior

| Situation | Recommended action |
|---|---|
| Python 3.12 cannot be found | Install Python 3.12 or specify its executable with `-PythonPath` when creating the environment. |
| `-SkipInstall` reports an environment mismatch | Run `run.bat` without that switch so it can install the exact pinned requirements. |
| A generated table, figure, or submission directory is missing | Regenerate outputs. Provide the required Word templates if document synchronization is needed. |
| Word PDF export fails | Confirm that desktop Microsoft Word is installed and available to the Windows user. The direct Python entry point reproduces computational outputs independently of Word rendering. |
| A source/output hash differs | Inspect the changed file and reproduce relevant outputs. Do not treat an old manifest as validation of edited or deleted artifacts. |
| A manuscript numerical claim differs | Inspect `revision_claim_comparison.csv`, input data, package versions, fold assignments, and parameters. Preserve the discrepancy rather than replacing calculated values with expected scores. |
| Execution takes longer than anticipated | Allow the full bootstrap, split-sensitivity, SHAP, and proxy-group calculations to finish; elapsed time is machine-dependent. |

Successful execution establishes computational and document consistency within the stated checks. It does not supply missing chemical evidence or remove the experimental limitations described above.
