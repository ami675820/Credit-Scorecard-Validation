| feature                 | dtype   |   n_unique |   missing_count | role        | business_description                                                |
|:------------------------|:--------|-----------:|----------------:|:------------|:--------------------------------------------------------------------|
| checking_status         | str     |          4 |               0 | categorical | Status of existing checking account and immediate liquidity signal. |
| duration_months         | int64   |         33 |               0 | numeric     | Requested loan tenor in months.                                     |
| credit_history          | str     |          5 |               0 | categorical | Observed repayment behavior on prior obligations.                   |
| purpose                 | str     |         10 |               0 | categorical | Declared use of proceeds.                                           |
| credit_amount           | int64   |        921 |               0 | numeric     | Original principal balance requested by the borrower.               |
| savings_status          | str     |          5 |               0 | categorical | Savings balance tier as a proxy for financial resilience.           |
| employment_status       | str     |          5 |               0 | categorical | Employment tenure grouping.                                         |
| installment_rate        | int64   |          4 |               0 | numeric     | Installment burden as a share of disposable income.                 |
| personal_status_sex     | str     |          4 |               0 | categorical | Applicant demographic status code supplied by the source dataset.   |
| other_debtors           | str     |          3 |               0 | categorical | Presence of guarantors or co-applicants.                            |
| residence_since         | int64   |          4 |               0 | numeric     | Years at current residence bucket.                                  |
| property_type           | str     |          4 |               0 | categorical | Collateral or property ownership proxy.                             |
| age_years               | int64   |         53 |               0 | numeric     | Borrower age in years.                                              |
| other_installment_plans | str     |          3 |               0 | categorical | External installment commitments.                                   |
| housing                 | str     |          3 |               0 | categorical | Housing occupancy status.                                           |
| existing_credits        | int64   |          4 |               0 | numeric     | Count of concurrent credit facilities.                              |
| job                     | str     |          4 |               0 | categorical | Employment skill band.                                              |
| num_dependents          | int64   |          2 |               0 | numeric     | Number of dependents maintained by the borrower.                    |
| telephone               | str     |          2 |               0 | categorical | Availability of a registered telephone line.                        |
| foreign_worker          | str     |          2 |               0 | categorical | Foreign worker indicator from the source dataset.                   |
| target_bad              | int64   |          2 |               0 | target      | Binary validation target where 1 indicates bad credit performance.  |