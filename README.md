# Credit Scorecard Validation

An end-to-end model validation project for a traditional credit scorecard using the German Credit dataset. The project is structured as a bank-style independent validation review rather than a generic machine learning exercise.

## Project Objective

Replicate a developer-built logistic scorecard, validate its discriminatory power and stability, benchmark it against a challenger XGBoost model, and issue a validator recommendation using governance-oriented evidence.

## Architecture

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
`-- requirements.txt
```

## Methodology

1. Load the raw German Credit snapshot and standardize the validation target as `bad=1`.
2. Perform data understanding with target distribution, missing-value review, numeric and categorical summaries, and correlation analysis.
3. Build a developer scorecard using:
   - stratified 80/20 split
   - Weight of Evidence transformation
   - Information Value screening
   - logistic regression with optional sigmoid calibration
4. Validate the scorecard with ROC-AUC, KS, Gini, PSI, confusion metrics, and business interpretation.
5. Benchmark the scorecard against an XGBoost challenger.
6. Run sensitivity tests and governance diagnostics including VIF, overfitting review, and leakage screening.
7. Produce a validation report with severity-ranked findings and a final recommendation.

## Formulas Used

- `WoE = ln(%Good / %Bad)`
- `IV = sum((%Good - %Bad) * WoE)`
- `Gini = 2 * AUC - 1`
- `PSI = sum((Pi - Qi) * ln(Pi / Qi))`
- `KS = max(TPR - FPR)`

## Current Validation Findings

The current run of `python main.py` produced:

- Test ROC-AUC: `0.788`
- KS Statistic: `0.481`
- Gini Coefficient: `0.576`
- PSI: `0.110` (`moderate drift`)
- Final recommendation: `Rejected`

Key validator interpretation:

- The logistic scorecard has acceptable rank ordering power for a small benchmark dataset.
- Population stability is not broken, but moderate drift is present and would require structured monitoring.
- The strongest variable (`checking_status`) shows very high IV, which merits challenge and source-lineage review before approval.
- The XGBoost challenger marginally improves AUC, but the uplift is not large enough to outweigh explainability and governance costs in a banking scorecard setting.


## Business Interpretation

- Borrower checking-account status and credit history are among the most informative default-risk separators.
- The model retains meaningful signal after reasonable binning changes, which is supportive for scorecard robustness.
- Performance drops when the strongest IV driver is removed, indicating dependency risk that should be acknowledged in monitoring and redevelopment planning.
- The challenger model demonstrates why pure predictive uplift is not the only decision criterion in regulated credit risk modeling.

## Outputs

Running `python main.py` generates:

- `outputs/tables/` for feature metadata, IV tables, WoE details, coefficients, VIF, sensitivity, and risk findings
- `outputs/metrics/` for validation metrics, KS table, PSI table, predicted probabilities, and model comparison
- `outputs/plots/` for EDA charts, ROC, KS, PSI, and challenger comparison visuals
- `report/validation_report.md` for the full validator report

## How to Run

```bash
py -3 -m pip install uv
py -3 -m uv sync
.venv\Scripts\python.exe main.py
```

Optional arguments:

```bash
.venv\Scripts\python.exe main.py --data-path data/raw/german.data --output-dir outputs --seed 42 --test-size 0.2
```


