# Credit Scorecard Validation Project Documentation



## Table of Contents
1. Executive Summary
2. Project Purpose and Business Context
3. What This Repository Does
4. Repository Structure
5. Technology Stack and Dependencies
6. Source Data and Dataset Context
7. Data Model and Feature Dictionary
8. End-to-End Pipeline Overview
9. Entrypoint Design in `main.py`
10. Preprocessing Layer
11. Weight of Evidence and Information Value Layer
12. Scorecard Replication Logic
13. Validation Metrics Framework
14. Challenger Model Framework
15. Sensitivity Testing and Stress Analysis
16. Governance Diagnostics and Model Risk Assessment
17. Generated Artifacts and Output Files
18. Current Results from the Latest Run
19. Interpretation of the Validation Conclusion
20. Notebook Walkthrough
21. How to Run the Project
22. How to Extend or Modify the Project
23. Strengths of the Current Implementation
24. Limitations and Risks
25. Recommendations for Improvement
26. Suggested Presentation Narrative
27. Glossary
28. Appendix A: Key Formulas
29. Appendix B: File-by-File Functional Summary
30. Appendix C: Output Inventory

## 1. Executive Summary

This repository is an end-to-end credit scorecard validation project built around the German Credit dataset. It is not framed as a generic machine learning experiment. Instead, it is intentionally organized as an independent model validation review, similar to what a bank or regulated lender would perform when evaluating a developer-built scorecard.

The project loads raw borrower-level data, standardizes the target into a `bad=1` convention, performs data understanding, reconstructs a logistic scorecard using Weight of Evidence (WoE) and Information Value (IV), evaluates validation metrics, benchmarks the scorecard against an XGBoost challenger, performs sensitivity testing, and compiles a risk-based recommendation.

The current pipeline run produces a logistic scorecard with:

- Test ROC-AUC of `0.788`
- KS statistic of `0.481`
- Gini coefficient of `0.576`
- PSI of `0.110`, interpreted as `moderate drift`
- Final recommendation of `Rejected`

The rejection is not because the scorecard has no predictive power. In fact, the discrimination is reasonably solid for a small benchmark dataset. The rejection is driven by governance-oriented concerns, especially the presence of at least one high-severity finding linked to suspiciously high IV concentration in `checking_status`, along with moderate population drift and measurable sensitivity to removing the strongest predictive feature.



## 2. Project Purpose and Business Context

Traditional credit scorecards remain widely used in regulated lending environments because they are explainable, relatively stable, easier to challenge, and easier to govern than more complex machine learning models. Even when a nonlinear model can slightly outperform a scorecard in predictive terms, banks may still prefer the scorecard if it is more interpretable and easier to control.

This project mirrors that practical reality. The main goal is not simply to maximize AUC. The main goal is to answer a broader question:

Can a replicated developer scorecard be supported from a validation, stability, governance, and monitoring perspective?

That framing changes the entire workflow. Instead of stopping after model fitting, the project asks:

- Does the model discriminate between good and bad borrowers?
- Is it stable across development and validation samples?
- Is it overly dependent on one or two dominant variables?
- Are the coefficients reasonably stable and interpretable?
- Is there any sign of leakage or proxy behavior?
- Does a challenger model produce enough uplift to justify greater complexity?
- What recommendation would an independent validator issue?

In real institutions, those questions are often more important than the headline predictive metric. This repository therefore works well as a compact example of validation thinking rather than only model development thinking.

## 3. What This Repository Does

At a high level, the repository performs six major jobs:

1. It ingests and standardizes the German Credit dataset.
2. It profiles the data for metadata, missingness, target balance, numeric summaries, categorical summaries, and correlations.
3. It recreates a developer-style logistic scorecard using WoE transformation and IV-based feature selection.
4. It evaluates the scorecard using discrimination, threshold, and stability metrics.
5. It compares the scorecard against an XGBoost challenger trained on the same train/test split.
6. It turns the evidence into model-risk findings and a validation recommendation.

This is important because the repository is not just a script that prints a metric. It produces a mini ecosystem of artifacts:

- processed data
- feature metadata
- validation tables
- diagnostic plots
- narrative report
- notebooks aligned to project stages

As a result, the project is closer to a reusable validation template than a one-off coding exercise.

## 4. Repository Structure

The repository layout is straightforward and functional:

```text
01_credit_scorecard_validation/
|-- data/
|   |-- raw/
|   `-- processed/
|-- notebooks/
|-- outputs/
|   |-- metrics/
|   |-- plots/
|   `-- tables/
|-- report/
|-- src/
|-- main.py
|-- pyproject.toml
|-- requirements.txt
`-- README.md
```

Each top-level area has a clear role:

- `data/raw/` contains the original German Credit files, including `german.data` and `german.doc`.
- `data/processed/` stores the processed CSV created by the pipeline.
- `src/` contains the implementation modules for preprocessing, WoE/IV, validation logic, metrics, challenger modeling, and utilities.
- `outputs/tables/` stores exported analytical tables such as IV summaries, coefficients, VIF, leakage checks, and risk findings.
- `outputs/metrics/` stores numeric evaluation outputs such as KS, PSI, train/test metrics, predicted probabilities, and model comparison results.
- `outputs/plots/` stores charts for EDA and diagnostics.
- `report/` stores narrative markdown documents, including the validation report and this documentation file.
- `notebooks/` provides a staged notebook walkthrough that mirrors the pipeline logic.
- `main.py` is the orchestration script that runs the complete workflow.


## 5. Technology Stack and Dependencies

The project uses Python 3.11 or later and relies on a focused set of analytics and modeling libraries.

### Core dependencies from `pyproject.toml`

- `pandas` for tabular data handling
- `numpy` for numeric computation
- `scikit-learn` for train/test splitting, logistic regression, calibration, metrics, preprocessing, and pipeline composition
- `xgboost` for the challenger model
- `matplotlib` and `seaborn` for visualizations
- `tabulate` for markdown-friendly table export
- `jupyter` and `nbformat` for notebook support

### Why this stack fits the use case

This stack is appropriate because the project needs both classical scorecard tooling and modern challenger modeling. Pandas and NumPy manage the analytic base. Scikit-learn handles most of the standard validation and modeling tasks cleanly. XGBoost provides a stronger nonlinear benchmark. Matplotlib and seaborn generate the documentation-ready plots.

The project does not depend on a heavy MLOps framework or cloud-specific tooling. That keeps the repository lightweight and easy to run locally, which is a good fit for demonstration, learning, and interview settings.

## 6. Source Data and Dataset Context

The project uses the German Credit dataset, a widely known benchmark in credit risk and classification tasks. The included `data/raw/german.doc` file provides the original dataset description. According to that documentation:

- There are `1000` instances.
- The source version used here contains `20` attributes.
- The attributes comprise `7` numeric and `13` categorical variables.
- The original label coding is `1 = good` and `2 = bad`.

The repository converts the original target into a validation-friendly binary target:

- `target_bad = 1` when `credit_risk == 2`
- `target_bad = 0` otherwise

That target convention is standard in scorecard validation because the event of interest is usually the adverse outcome, such as default, delinquency, or bad credit performance.

### Important business note from the source documentation

The original dataset documentation includes a cost matrix indicating that classifying a bad customer as good is much more costly than classifying a good customer as bad. This is relevant because it reinforces that model validation should not focus only on AUC. Precision, recall, threshold behavior, and business cost posture also matter.

### Data quality in this repository

The current processed dataset contains:

- `1000` total observations
- `700` good records
- `300` bad records
- `0` missing values across all features

This is a clean benchmark dataset. That makes the repository easier to run, but it also means the project does not need to demonstrate production-style missing data remediation beyond what is built into the challenger preprocessing pipeline.

## 7. Data Model and Feature Dictionary

The project's feature dictionary is defined in `src/preprocessing.py` through the `RAW_COLUMNS` list and `BUSINESS_DESCRIPTIONS` mapping.

### Feature inventory

The features are:

- `checking_status`
- `duration_months`
- `credit_history`
- `purpose`
- `credit_amount`
- `savings_status`
- `employment_status`
- `installment_rate`
- `personal_status_sex`
- `other_debtors`
- `residence_since`
- `property_type`
- `age_years`
- `other_installment_plans`
- `housing`
- `existing_credits`
- `job`
- `num_dependents`
- `telephone`
- `foreign_worker`
- `target_bad`

### Numeric and categorical mix

The code identifies feature types dynamically after loading the dataset:

- Numeric features are those with numeric dtype.
- Categorical features are the remaining non-target columns.

This is a practical design because it avoids hard-coding separate lists for most downstream steps.

### Business meaning of selected examples

- `checking_status` represents existing checking account status and serves as an immediate liquidity indicator.
- `credit_history` captures prior repayment behavior and is naturally predictive in credit risk settings.
- `savings_status` acts as a proxy for household financial resilience.
- `duration_months` reflects term length and often relates to repayment burden and product structure.
- `credit_amount` captures requested principal balance.
- `property_type` is a collateral or asset proxy.
- `housing` may distinguish between rent, ownership, or free housing situations.

### Metadata artifacts

The project exports metadata to:

- `outputs/tables/feature_metadata.csv`
- `outputs/tables/feature_metadata.md`

These files contain:

- feature name
- dtype
- unique count
- missing count
- role
- business description

This is a nice touch because it turns the raw dataset into a governed analytical asset with basic lineage and documentation.

## 8. End-to-End Pipeline Overview

The complete workflow in `main.py` follows a sensible validation sequence:

1. Build directory paths and ensure required folders exist.
2. Load the raw dataset and standardize the target.
3. Save a processed CSV version.
4. Profile the dataset and export EDA-style summaries.
5. Split the data into train and test samples with stratification.
6. Fit the logistic scorecard using WoE-transformed inputs.
7. Score train and test samples and compute validation metrics.
8. Build KS and PSI diagnostics.
9. Compute VIF, leakage checks, and sensitivity tests.
10. Train an XGBoost challenger for comparison.
11. Generate plots and export tables.
12. Build a validator-style markdown report.
13. Save a JSON run summary.

This flow is useful because it mirrors how an analyst would think through a validation assignment: understand the data, replicate the model, test its behavior, challenge it, and document the conclusion.

## 9. Entrypoint Design in `main.py`

`main.py` is the orchestration layer. It does not contain all business logic directly. Instead, it imports focused functions from `src/` modules and coordinates them.

### Command-line interface

The script accepts four command-line arguments:

- `--data-path`
- `--output-dir`
- `--seed`
- `--test-size`

Defaults are:

- raw data path under `data/raw/german.data`
- output directory under `outputs/`
- random seed `42`
- test size `0.2`

This makes the project reproducible while still allowing easy experimentation.

### Path handling

`main.py` sets `PROJECT_ROOT` based on its own file location and places that root on `sys.path`. It also sets `MPLCONFIGDIR` to a local `.mplconfig` directory. That design helps keep matplotlib configuration local to the project rather than writing elsewhere on the machine.

### Orchestration logic

The main function `run_validation_pipeline(...)` is the backbone of the project. It coordinates:

- data loading
- summary generation
- model fitting
- metric computation
- stress tests
- challenger execution
- plot generation
- output export
- report generation

The function returns a summary dictionary and writes the same summary to `outputs/metrics/run_summary.json`. That summary includes:

- train and test metrics
- PSI and PSI label
- recommendation
- selected features
- calibration note

### Report generation logic

The helper `build_validation_report(...)` converts core analytical results into a compact validator report in markdown. It builds sections for executive summary, methodology, dataset description, model replication, validation metrics, challenger results, sensitivity analysis, findings, severity counts, and the final recommendation.

This is a good design pattern because it separates computation from narrative generation.

## 10. Preprocessing Layer

The preprocessing logic lives in `src/preprocessing.py`.

### `load_raw_dataset`

This function:

- reads the raw fixed-width-like whitespace-separated file using `pandas.read_csv`
- assigns the predefined column names
- converts `credit_risk == 2` into `target_bad = 1`
- drops the original `credit_risk` column
- lowercases and strips categorical values

The categorical normalization step is helpful because it avoids case-related category mismatches later in the pipeline.

### `save_processed_dataset`

This writes the cleaned dataset to `data/processed/german_credit_processed.csv`. It provides a durable intermediate artifact that can be reused outside the main run.

### `feature_metadata`

This function builds a record for each column including dtype, uniqueness, missingness, role, and business description. It is a small but high-value governance feature.

### `identify_feature_types`

This function dynamically returns numeric and categorical feature lists. It excludes the target variable. The downstream modeling code uses these lists for EDA, plotting, and challenger preprocessing.

### `split_dataset`

This uses `train_test_split` with:

- `test_size` from the CLI
- `random_state = seed`
- `stratify = target_bad`

Stratification is appropriate because the target is imbalanced at 70/30 and the validation metrics should not be distorted by random class shifts.

### Summary functions

The module also provides:

- `missing_value_summary`
- `target_distribution`
- `numeric_summary`
- `categorical_summary`
- `correlation_frame`

Together, these form the data understanding stage. The code is simple, readable, and adequate for a benchmark validation repository.

## 11. Weight of Evidence and Information Value Layer

The core scorecard transformation logic lives in `src/woe_iv.py`.

### Why WoE matters here

WoE is commonly used in scorecard development because it translates categorical or binned numeric values into a log-odds style representation. It also supports interpretability and makes the relationship between bins and risk easier to review.

IV provides a univariate measure of predictive separation strength. Together, WoE and IV are standard scorecard tools.

### Main class: `ScorecardWOETransformer`

This class manages:

- binning rules
- WoE maps
- per-feature WoE tables
- IV summary table

### Binning strategy

For numeric variables, the transformer:

- computes quantile-based edges using up to `5` bins by default
- removes duplicate quantile boundaries
- forces the first and last edges to `-inf` and `inf`
- creates fallback edges if the variable has too little variation

For categorical variables, the transformer:

- stores the observed categories from training
- maps missing values to `missing`
- maps unseen categories at transform time to `unseen`

This is a practical approach because it handles small datasets robustly and avoids transform-time errors on unseen categories.

### Smoothing

The transformer uses a smoothing value of `0.5` when calculating good and bad distributions. This helps avoid division-by-zero and infinite WoE in sparse bins.

### Exported statistics

For each feature, the code computes:

- total count
- good count
- bad count
- good distribution
- bad distribution
- WoE
- IV component
- bad rate

These are exported through `export_woe_tables()` and later written to `outputs/tables/woe_detail.csv`.

### IV classification

The project labels IV strength as:

- `< 0.02`: `useless`
- `< 0.10`: `weak`
- `< 0.30`: `medium`
- otherwise: `strong`

This makes the output easy to interpret in a scorecard context.

### Feature selection

The transformer selects features using:

- minimum IV threshold of `0.02`
- maximum of `12` features

If no features pass the threshold, it falls back to the strongest available features. This makes the pipeline resilient even on weak datasets.

## 12. Scorecard Replication Logic

The model replication logic lives in `src/validation.py`, mainly in `fit_logistic_scorecard(...)`.

### Step 1: choose candidate features

All non-target features are eligible unless explicitly excluded. The function also supports:

- `excluded_features`
- `force_features`
- `min_iv`
- `max_features`
- `max_bins`

That makes the same function useful for both the base model and stress scenarios.

### Step 2: fit WoE transformation

The transformer is fitted on training data only, which is the correct leakage-safe practice. Training and test data are then transformed with the same learned binning and WoE mappings.

### Step 3: select features by IV

The function copies the IV summary and selects up to 12 features meeting the minimum IV threshold. In the latest run, the selected features are:

- `checking_status`
- `credit_history`
- `savings_status`
- `duration_months`
- `purpose`
- `property_type`
- `employment_status`
- `other_installment_plans`
- `housing`
- `credit_amount`
- `personal_status_sex`
- `foreign_worker`

### Step 4: fit logistic regression

The base model is:

- `LogisticRegression`
- `max_iter = 1000`
- `class_weight = "balanced"`
- `random_state = seed`

The use of `class_weight="balanced"` is sensible because the dataset has a 70/30 class split and the adverse class is the one of greatest interest.

### Step 5: optional calibration

After the logistic model is fitted, the code measures:

- the mean predicted probability on the training sample
- the observed bad rate on the training sample
- the absolute gap between them
- the Brier score

Calibration is applied only when both of these are true:

- calibration gap is greater than `0.03`
- Brier score is greater than `0.16`

If calibration is needed, the code trains:

- `CalibratedClassifierCV`
- sigmoid method
- 3-fold cross-validation

In the current run, calibration was applied because the alignment gap was `0.140`.

This is a thoughtful design choice. Many toy scorecard projects ignore calibration entirely, but probability alignment matters in risk management.

### Step 6: coefficient export

The function exports:

- feature
- coefficient
- odds multiplier

These are written to `outputs/tables/logistic_coefficients.csv`.

An important nuance is that the exported coefficients come from the original logistic model even if calibration is later applied. That is acceptable because calibration changes the probability mapping rather than the underlying WoE-based coefficient interpretation.

## 13. Validation Metrics Framework

The metric logic lives in `src/metrics.py`.

### Classification metrics

`compute_classification_metrics(...)` returns:

- AUC
- KS
- KS threshold
- Gini
- precision
- recall
- F1
- TN
- FP
- FN
- TP

This gives both ranking metrics and threshold-based confusion information.

### Threshold behavior

Predicted labels are created using a default threshold of `0.5`. That is straightforward, but in a real portfolio the threshold would usually be business-calibrated against approval policy, risk appetite, pricing, or expected loss.

### KS calculation

KS is computed from the ROC curve as the maximum difference between TPR and FPR. This is standard for scorecard validation.

The project also generates a decile-style KS table through `ks_table(...)`, which:

- ranks observations by score
- divides them into `10` buckets
- computes cumulative bad and good rates
- computes bucket-level KS spread

The result is exported to `outputs/metrics/ks_table.csv` and plotted as `outputs/plots/ks_curve.png`.

### Gini

Gini is calculated as:

`2 * AUC - 1`

This is standard for binary classification in credit risk.

### PSI

The function `calculate_population_stability(...)` measures population stability between training and test predicted probabilities. It:

- builds probability bins from expected sample quantiles
- applies those bins to both expected and actual score distributions
- computes bucket shares
- calculates PSI components and total PSI

The project interprets PSI as:

- `< 0.10`: stable
- `< 0.25`: moderate drift
- otherwise: unstable

This PSI implementation measures score-distribution drift, not raw feature-level drift. That is an important distinction and should be clear when presenting results.

### Visualization functions

The metrics module also generates:

- ROC curve
- KS diagnostic plot
- PSI distribution plot
- model comparison bar chart
- numeric histograms
- categorical bar charts
- correlation heatmap

This gives the repository a presentation-ready output layer rather than only CSV files.

## 14. Challenger Model Framework

The challenger model logic lives in `src/challenger.py`.

### Purpose of the challenger

The challenger model exists to answer a common validation question:

If a more flexible model is tried on the same data, is the uplift meaningful enough to justify greater complexity?

This is exactly the right question for a validation-oriented project.

### Preprocessing for challenger

The code builds a `ColumnTransformer` with:

- median imputation for numeric variables
- most-frequent imputation for categorical variables
- one-hot encoding for categorical variables

This is a standard and reliable preprocessing stack for tabular classification.

### XGBoost settings

The challenger uses:

- `n_estimators = 250`
- `max_depth = 3`
- `learning_rate = 0.05`
- `subsample = 0.9`
- `colsample_bytree = 0.9`
- `reg_lambda = 1.0`
- `min_child_weight = 2`
- binary logistic objective
- `eval_metric = "logloss"`
- `random_state = seed`

These are moderate, sensible parameters. The model is not aggressively optimized. It is being used as a benchmark rather than a production-tuned champion.

### Outputs

The challenger returns:

- fitted pipeline
- test probabilities
- metrics dictionary
- comparison narrative

The resulting metrics are written into `outputs/metrics/model_comparison.csv` alongside the scorecard metrics.

### Interpretation

In the latest run, the challenger does improve AUC slightly, but not by much. That is exactly the kind of result that supports a validation discussion about predictive lift versus governance cost.

## 15. Sensitivity Testing and Stress Analysis

Sensitivity testing is implemented in `sensitivity_analysis(...)` inside `src/validation.py`.

This is one of the strongest parts of the project because it moves beyond static performance reporting.

### Scenario 1: Remove strongest IV variable

The code identifies the highest-IV feature and refits the scorecard without it.

Purpose:

- test concentration risk
- assess dependency on a dominant driver

In the current run, removing `checking_status` reduces AUC by about `0.062`, which is material.

### Scenario 2: Perturb WoE bins

The code reduces numeric bin granularity from `5` bins to `3`.

Purpose:

- test robustness to reasonable modeling judgment changes
- assess how sensitive the model is to binning design

This stress has very little effect in the latest run, which is a positive sign.

### Scenario 3: Small train/test variations

The code repeatedly samples `95%` of train and test data under nearby seeds and averages the results.

Purpose:

- approximate split sensitivity
- see whether conclusions change materially under minor sample variation

Again, the impact is very small in the latest run, which supports stability.

### Scenario 4: Feature removal experiments

The code removes each of the top three IV features one at a time and keeps the worst result.

Purpose:

- generalize the concentration-risk check beyond a single feature
- identify the most damaging single-feature dependency

This ends up pointing back to the same core issue: the model depends materially on `checking_status`.

### Value of the sensitivity layer

Many small credit-model projects stop after AUC and KS. This repository goes further by asking whether the validation conclusion is robust to defensible modeling judgment changes. That makes it much more aligned to genuine independent validation.

## 16. Governance Diagnostics and Model Risk Assessment

Governance diagnostics are split across multiple functions in `src/validation.py`.

### Variance Inflation Factor

`compute_vif(...)` evaluates multicollinearity among the selected WoE-transformed features by regressing each feature on the others and converting the resulting R-squared into VIF.

In the current run:

- maximum VIF is `1.35`

That is low and reassuring. Multicollinearity is not a major issue here.

### Leakage checks

`leakage_checks(...)` runs three screens:

1. duplicate feature rows
2. suspiciously high IV features
3. numeric target correlation screen

The thresholds used are:

- duplicate rate greater than `5%` becomes high severity
- IV greater than `0.50` becomes suspicious
- absolute raw numeric target correlation greater than `0.70` is flagged

Current leakage results:

- duplicate feature rows: low
- suspiciously high IV features: `checking_status`, high
- numeric target correlation: low

This is the main reason the validation recommendation is not favorable.

### Risk finding compilation

`compile_risk_findings(...)` turns technical evidence into severity-ranked findings across:

- overfitting
- stability
- multicollinearity
- data leakage
- sensitivity

Severity logic is rule-based and easy to explain.

### Recommendation logic

The final recommendation is produced by `recommendation_from_findings(...)` in `src/utils.py`.

The logic is:

- `Rejected` if AUC < `0.65`
- `Rejected` if PSI > `0.25`
- `Rejected` if any high-severity findings exist
- otherwise `Conditionally Approved`

This means the system effectively has two outcomes:

- `Rejected`
- `Conditionally Approved`

There is no fully `Approved` state in the current implementation. That is not a bug, but it is a design choice worth noting.

## 17. Generated Artifacts and Output Files

The project produces a rich output package.

### Processed data

- `data/processed/german_credit_processed.csv`

### Metric outputs

- `outputs/metrics/run_summary.json`
- `outputs/metrics/train_metrics.csv`
- `outputs/metrics/validation_metrics.csv`
- `outputs/metrics/ks_table.csv`
- `outputs/metrics/psi_table.csv`
- `outputs/metrics/model_comparison.csv`
- `outputs/metrics/predicted_probabilities.csv`

### Table outputs

- `outputs/tables/feature_metadata.csv`
- `outputs/tables/feature_metadata.md`
- `outputs/tables/missing_value_summary.csv`
- `outputs/tables/target_distribution.csv`
- `outputs/tables/numeric_summary.csv`
- `outputs/tables/categorical_summary.csv`
- `outputs/tables/iv_summary.csv`
- `outputs/tables/woe_detail.csv`
- `outputs/tables/logistic_coefficients.csv`
- `outputs/tables/vif_table.csv`
- `outputs/tables/leakage_checks.csv`
- `outputs/tables/sensitivity_analysis.csv`
- `outputs/tables/risk_findings.csv`

### Plot outputs

- `outputs/plots/numeric_histograms.png`
- `outputs/plots/categorical_bars.png`
- `outputs/plots/correlation_heatmap.png`
- `outputs/plots/roc_curve.png`
- `outputs/plots/ks_curve.png`
- `outputs/plots/psi_distribution.png`
- `outputs/plots/challenger_comparison.png`

### Narrative outputs

- `report/validation_report.md`
- `report/project_documentation.md`

This makes the repository easy to use in demos and review meetings because both machine-readable and human-readable deliverables are created.

## 18. Current Results from the Latest Run

The latest local pipeline execution produced the following headline results.

### Target distribution

- good: `700` records
- bad: `300` records
- bad rate: `30%`

### Train performance

- AUC: `0.817`
- KS: `0.503`
- Gini: `0.634`
- Precision: `0.660`
- Recall: `0.438`
- F1: `0.526`

### Test performance

- AUC: `0.788`
- KS: `0.481`
- Gini: `0.576`
- Precision: `0.676`
- Recall: `0.417`
- F1: `0.515`

### Stability

- PSI: `0.110`
- interpretation: `moderate drift`

### Challenger comparison

Logistic scorecard:

- AUC: `0.788`
- KS: `0.481`
- Gini: `0.576`
- Precision: `0.676`
- Recall: `0.417`

XGBoost challenger:

- AUC: `0.795`
- KS: `0.467`
- Gini: `0.589`
- Precision: `0.644`
- Recall: `0.483`

### Selected scorecard features

- `checking_status`
- `credit_history`
- `savings_status`
- `duration_months`
- `purpose`
- `property_type`
- `employment_status`
- `other_installment_plans`
- `housing`
- `credit_amount`
- `personal_status_sex`
- `foreign_worker`

### Highest IV variables

Top IV values from `outputs/tables/iv_summary.csv`:

- `checking_status`: `0.609`
- `credit_history`: `0.262`
- `savings_status`: `0.214`
- `duration_months`: `0.213`
- `purpose`: `0.150`

The very high IV of `checking_status` is the most notable governance concern.

### Coefficient profile

All selected coefficients are negative in the current export. In a WoE-transformed scorecard, the sign should be interpreted in the context of how bins are encoded and how bad/good distributions map into WoE. Negative coefficients do not automatically mean a variable reduces risk in a plain-language sense. The important point is that the variables remain directionally informative within the fitted logistic structure.

### Sensitivity results

- Remove strongest IV variable: AUC delta `-0.062`
- Perturb WoE bins: AUC delta `+0.001`
- Small train/test variations: AUC delta approximately `-0.000`
- Worst feature removal experiment: AUC delta `-0.062`

This combination suggests the scorecard is robust to binning and small sample changes, but materially dependent on the strongest predictor.

### Risk findings

- Overfitting: `Low`
- Stability: `Medium`
- Multicollinearity: `Low`
- Data leakage: `High`
- Sensitivity: `Medium`

Final recommendation:

- `Rejected`

## 19. Interpretation of the Validation Conclusion

The current conclusion is best understood as:

The model is usable as an educational or benchmark scorecard, but not cleanly supportable as a production-ready governed model without remediation.

Why the scorecard still looks respectable:

- AUC is comfortably above random and reasonably strong for a compact benchmark.
- Train-test gap is small enough to avoid major overfitting concern.
- VIF is low, which supports coefficient stability.
- The scorecard is explainable and easier to govern than the challenger.

Why the scorecard is still rejected:

- one feature has unusually high IV, which raises proxy or leakage concerns
- PSI shows moderate drift, so stability is not fully clean
- sensitivity testing shows noticeable dependence on the strongest variable

This is realistic. Many real-world validation conclusions are not "the model is terrible." They are "the model works, but we cannot sign off without remediation and stronger controls."

## 20. Notebook Walkthrough

The notebooks are arranged as a staged learning and review sequence:

### `01_data_understanding.ipynb`

Title summary:

`# Data Understanding`

Purpose:

- review portfolio composition
- inspect variable coverage
- identify first-order risk signals before modeling

### `02_developer_scorecard.ipynb`

Title summary:

`# Developer Scorecard Replication`

Purpose:

- reconstruct the developer model
- apply WoE transformation
- review IV ranking
- inspect logistic coefficients

### `03_validation_metrics.ipynb`

Title summary:

`# Validation Metrics`

Purpose:

- examine rank ordering power
- inspect threshold performance
- review stability measures

### `04_challenger_model.ipynb`

Title summary:

`# Challenger Model`

Purpose:

- benchmark the replicated scorecard
- compare against XGBoost on the same sample

### `05_sensitivity_testing.ipynb`

Title summary:

`# Sensitivity Testing`

Purpose:

- challenge the robustness of the model
- test whether conclusions depend on specific modeling choices

### `06_model_risk_assessment.ipynb`

Title summary:

`# Model Risk Assessment`

Purpose:

- consolidate diagnostics
- rank findings by severity
- support final recommendation logic

### Why the notebook sequence matters

The notebooks map closely to the story an interviewer, validator, or stakeholder would expect. They are not random scratch work. They are staged like a review pack.

## 21. How to Run the Project

The README already provides the essential commands:

```bash
py -3 -m pip install uv
py -3 -m uv sync
.venv\Scripts\python.exe main.py
```

Optional argument example:

```bash
.venv\Scripts\python.exe main.py --data-path data/raw/german.data --output-dir outputs --seed 42 --test-size 0.2
```

### Expected execution behavior

On a successful run, the script will:

- read the raw dataset
- regenerate the processed dataset
- overwrite metrics, tables, and plots in `outputs/`
- rewrite `report/validation_report.md`
- print the JSON run summary to the terminal

### Reproducibility notes

The project is deterministic under a fixed seed because:

- the train/test split uses the seed
- logistic regression uses the seed
- XGBoost uses the seed
- sensitivity scenarios are based on deterministic seed offsets

## 22. How to Extend or Modify the Project

This project is easy to extend because responsibilities are fairly well separated.

### To change the dataset

Update:

- raw input file
- column schema in `RAW_COLUMNS`
- feature descriptions in `BUSINESS_DESCRIPTIONS`

If the target convention changes, modify `load_raw_dataset`.

### To change scorecard feature selection

Modify:

- `min_iv`
- `max_features`
- `excluded_features`
- `force_features`

inside or through `fit_logistic_scorecard(...)`.

### To change binning behavior

Modify the WOE transformer settings:

- `max_bins`
- `min_bin_size`
- `smoothing`

This would let you test alternative scorecard design philosophies.

### To change the recommendation policy

Modify `recommendation_from_findings(...)` in `src/utils.py`.

For example, you could introduce:

- `Approved`
- `Conditionally Approved`
- `Rejected`

with more nuanced thresholds.

### To add more governance checks

You could extend `compile_risk_findings(...)` or add new diagnostics such as:

- score calibration drift over time
- subgroup fairness review
- reason-code stability
- monotonicity checks on WoE bins
- reject inference discussion
- benchmark against alternative generalized linear models

### To productionize further

You could add:

- unit tests
- schema validation
- logging
- configuration files
- CI checks
- artifact versioning

The project is already modular enough to support those additions.

## 23. Strengths of the Current Implementation

This repository has several strong qualities.

### It is validation-oriented, not only model-oriented

That makes it stand out from many machine learning projects which stop after fitting a model.

### It balances technical depth with readability

The code is small enough to understand quickly, but covers real scorecard concepts such as WoE, IV, KS, PSI, challenger benchmarking, calibration, and sensitivity testing.

### It produces multiple artifact types

Outputs include tables, plots, markdown reports, processed data, and notebooks. That is excellent for communication and portfolio use.

### It uses sensible modularization

Each source file has a relatively clear purpose:

- utilities
- preprocessing
- transformation
- validation
- metrics
- challenger

### It includes business interpretation

The project does not leave the user with raw numbers only. It translates outputs into findings and a recommendation.

### It demonstrates good validation instincts

Specific good instincts include:

- training transformations on train only
- calibration review
- stability measurement
- challenger benchmarking
- leakage screening
- sensitivity analysis

## 24. Limitations and Risks

The repository is strong for its size, but it also has clear limitations.

### It uses a benchmark dataset, not a production portfolio

The German Credit dataset is widely used and convenient, but it does not capture the complexity of a live bank portfolio.

### The train/test split stands in for temporal validation

Real credit validation usually cares about out-of-time stability. Here, train/test sampling is random and stratified. That is useful, but not equivalent to a time-based validation design.

### PSI is measured on score distributions only

Feature-level PSI, characteristic analysis, or segment-level drift are not included.

### Recommendation logic is simple

The recommendation function is intentionally compact. It is easy to explain, but not as nuanced as a full model governance framework.

### Leakage screening is heuristic

High IV and correlation checks are useful screens, but they are not substitutes for real lineage tracing or data-control review.

