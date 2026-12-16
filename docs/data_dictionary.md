# Data dictionary

Phase 1 uses the Home Credit application tables. Column descriptions below follow the competition file `HomeCredit_columns_description.csv`. This repository does not ship that file.

The public description of `TARGET` is: 1 means the client had payment difficulties (late payment more than X days on at least one of the first Y installments of the loan in the sample), and 0 means all other cases. The description does not give numeric values for X and Y. This project does not assume a default horizon.

`SK_ID_CURR` is the loan identifier in the sample. It is not a predictive feature.

## Columns used by the pipeline

| Column | Role |
| --- | --- |
| SK_ID_CURR | Loan id. Excluded from predictors. |
| TARGET | Label on `application_train.csv` only. Absent from the competition test file. |
| NAME_CONTRACT_TYPE | Cash or revolving loan. |
| CODE_GENDER | Protected attribute. `XNA` is treated as missing. Kept for fairness checks, not in the default predictor list. |
| AMT_INCOME_TOTAL | Client income. |
| AMT_CREDIT | Credit amount of the loan. This table has no separate requested-limit field. |
| AMT_ANNUITY | Loan annuity. |
| AMT_GOODS_PRICE | Goods price for consumer loans. |
| NAME_INCOME_TYPE | Income type. |
| NAME_EDUCATION_TYPE | Protected attribute. Not in the default predictor list. |
| NAME_FAMILY_STATUS | Protected attribute. Not in the default predictor list. |
| NAME_HOUSING_TYPE | Housing situation. |
| DAYS_BIRTH | Age in days at application, negative. |
| DAYS_EMPLOYED | Days before application that employment started. `365243` is treated as a non-employment sentinel and set to missing. Other positive values are also set to missing. |
| OCCUPATION_TYPE | Protected attribute. Not in the default predictor list. |
| CNT_FAM_MEMBERS | Family size. |
| ORGANIZATION_TYPE | Protected attribute. Not in the default predictor list. |
| EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3 | External scores. Excluded from the default predictor list. |

Other Home Credit tables (bureau, previous applications, installments) are out of scope for phase 1.

## Engineered features

Denominators that are missing or zero produce a missing ratio, not infinity. Credit-to-income is not labeled as debt-to-income. The application table does not contain monthly debt or revolving utilization, and those values are not invented.

| Feature | Formula |
| --- | --- |
| AGE_YEARS | `(-DAYS_BIRTH) / 365.25` |
| EMPLOYMENT_DURATION_YEARS | `(-DAYS_EMPLOYED) / 365.25` after sentinel days are missing |
| CREDIT_TO_INCOME | `AMT_CREDIT / AMT_INCOME_TOTAL` |
| ANNUITY_TO_INCOME | `AMT_ANNUITY / AMT_INCOME_TOTAL` |
| CREDIT_TO_GOODS_PRICE | `AMT_CREDIT / AMT_GOODS_PRICE` |
| CREDIT_TO_ANNUITY | `AMT_CREDIT / AMT_ANNUITY` |
| INCOME_PER_HOUSEHOLD_MEMBER | `AMT_INCOME_TOTAL / CNT_FAM_MEMBERS` |
| EMPLOYMENT_TO_AGE | `EMPLOYMENT_DURATION_YEARS / AGE_YEARS` |

`AGE_YEARS` is an intermediate used by the employment-to-age ratio.

## Synthetic applicants

`scripts/generate_synthetic.py` writes fictional people with income, a credit score, monthly debt, expenses, employment, utilization, payment history, and a requested limit. Those fields are not on the Home Credit application table. The file is marked `record_type=synthetic`, has no `TARGET`, and is not an input to `prepare_data.py`.

Named edge cases include high income with a low score, low income with a high score, high debt, zero debt, high utilization, utilization above 1, an excessive requested limit, zero and missing income, a missing score, missing and negative employment, a negative or zero requested limit, and an unrecognized payment-history string.

## Leakage and fairness

- Identifiers and `TARGET` are excluded from the default predictor list.
- Protected columns above are retained on the processed tables and excluded from that list.
- No imputer, encoder, or scaler is fit before or during the split.
- The holdout id list is hashed and written to `data/processed/test_lock.json`.
- Region, occupation, and organization can proxy for protected traits. They are documented here so a later model review can decide whether to keep them. Occupation and organization are already outside the default predictor list.
