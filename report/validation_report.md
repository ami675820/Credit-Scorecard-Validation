# Credit Scorecard Validation Report

## 1. Executive Summary
- The replicated logistic scorecard produced a test ROC-AUC of 0.788, KS of 0.481, and Gini of 0.576.
- Population stability between development and validation samples measured PSI at 0.110, indicating moderate drift.
- The independent validation recommendation is **Rejected**.

## 2. Objective
This validation reviewed a replicated credit scorecard built on the German Credit dataset to assess discriminatory power, stability, governance suitability, and overall fitness for continued use in a banking scorecard context.

## 3. Scope
The review covered dataset understanding, scorecard replication, independent validation metrics, challenger benchmarking, sensitivity testing, and model risk diagnostics over a development sample of 800 records and a validation sample of 200 records.

## 4. Methodology
- Developer model replicated as a stratified 80/20 logistic regression scorecard using WoE-transformed predictors.
- Independent validation assessed discrimination, calibration posture, portfolio stability, sensitivity, challenger performance, and governance diagnostics.
- Sigmoid calibration was applied because the uncalibrated logistic output showed a meaningful alignment gap of 0.140 against observed training bad rates.

## 5. Dataset Description
The source dataset contains 20 borrower attributes spanning liquidity, credit history, affordability, and collateral proxies. The validation target was recoded as `bad=1` and `good=0`.

| feature                 | role        | business_description                                                |
|:------------------------|:------------|:--------------------------------------------------------------------|
| checking_status         | categorical | Status of existing checking account and immediate liquidity signal. |
| duration_months         | numeric     | Requested loan tenor in months.                                     |
| credit_history          | categorical | Observed repayment behavior on prior obligations.                   |
| purpose                 | categorical | Declared use of proceeds.                                           |
| credit_amount           | numeric     | Original principal balance requested by the borrower.               |
| savings_status          | categorical | Savings balance tier as a proxy for financial resilience.           |
| employment_status       | categorical | Employment tenure grouping.                                         |
| installment_rate        | numeric     | Installment burden as a share of disposable income.                 |
| personal_status_sex     | categorical | Applicant demographic status code supplied by the source dataset.   |
| other_debtors           | categorical | Presence of guarantors or co-applicants.                            |
| residence_since         | numeric     | Years at current residence bucket.                                  |
| property_type           | categorical | Collateral or property ownership proxy.                             |
| age_years               | numeric     | Borrower age in years.                                              |
| other_installment_plans | categorical | External installment commitments.                                   |
| housing                 | categorical | Housing occupancy status.                                           |
| existing_credits        | numeric     | Count of concurrent credit facilities.                              |
| job                     | categorical | Employment skill band.                                              |
| num_dependents          | numeric     | Number of dependents maintained by the borrower.                    |
| telephone               | categorical | Availability of a registered telephone line.                        |
| foreign_worker          | categorical | Foreign worker indicator from the source dataset.                   |
| target_bad              | target      | Binary validation target where 1 indicates bad credit performance.  |

## 6. Model Replication
The replicated scorecard selected the following WoE-transformed features: checking_status, credit_history, savings_status, duration_months, purpose, property_type, employment_status, other_installment_plans, housing, credit_amount, personal_status_sex, foreign_worker.

Key coefficient evidence is available in `outputs/tables/logistic_coefficients.csv`, while detailed WoE evidence is stored in `outputs/tables/woe_detail.csv`.

## 7. Validation Metrics
- ROC-AUC: 0.788
- KS Statistic: 0.481
- Gini Coefficient: 0.576
- Precision: 0.676
- Recall: 0.417
- F1 Score: 0.515
- PSI: 0.110 (moderate drift)

Business interpretation: the scorecard demonstrates acceptable rank-order power, with portfolio stability judged as moderate drift. This suggests the model can differentiate higher-risk obligors with room for monitoring.

## 8. Challenger Model Results
| model              |   auc |    ks |   gini |   precision |   recall |
|:-------------------|------:|------:|-------:|------------:|---------:|
| Logistic scorecard | 0.788 | 0.481 |  0.576 |       0.676 |    0.417 |
| XGBoost challenger | 0.795 | 0.467 |  0.589 |       0.644 |    0.483 |

The challenger XGBoost model is included as a benchmark for predictive lift. Any performance uplift should be weighed against materially lower transparency, more complex governance, and reduced ease of reason-code generation relative to a logistic scorecard.

## 9. Sensitivity Analysis
- **Remove strongest IV variable**: delta AUC -0.062, delta KS -0.133, delta Gini -0.125. A large decline here indicates concentrated dependency on a single driver.
- **Perturb WoE bins**: delta AUC 0.001, delta KS 0.036, delta Gini 0.002. This probes whether score power is stable to reasonable binning judgment changes.
- **Small train/test variations**: delta AUC -0.000, delta KS -0.004, delta Gini -0.001. This approximates split sensitivity without changing the underlying development data source.
- **Feature removal experiments**: delta AUC -0.062, delta KS -0.133, delta Gini -0.125. This isolates how broadly the model depends on the leading predictors rather than one specific variable.

## 10. Model Risk Findings
- **Overfitting (Low)**: Train-test AUC gap is 0.029. Large gaps suggest the replicated scorecard may not generalize consistently to new production populations.
- **Stability (Medium)**: Portfolio drift PSI is 0.110. Population drift above policy thresholds implies monitoring, recalibration, or redevelopment may be needed.
- **Multicollinearity (Low)**: Maximum VIF is 1.35. Higher multicollinearity weakens coefficient stability and can complicate factor-level interpretation.
- **Data leakage (High)**: Source-data screening completed using duplication, IV, and raw correlation checks. Any high-severity leakage finding would block approval until lineage and source controls are remediated.
- **Sensitivity (Medium)**: Worst stressed AUC delta is -0.062. Material degradation under reasonable perturbations implies score dependence on unstable development choices.

## 11. Severity Ratings
High findings: 1  
Medium findings: 2  
Low findings: 2

## 12. Final Recommendation
**Rejected**

Rationale: the recommendation reflects the balance of discriminatory performance, stability evidence, and residual model risk findings. Validation would expect quarterly monitoring, documented remediation, and governance sign-off before any production reliance.
