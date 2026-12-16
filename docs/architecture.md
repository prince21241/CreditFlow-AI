# Architecture

CreditFlow AI is planned as a simulated credit-risk and underwriting platform. Phase 1 implements the data path only.

```text
application_train.csv  --> ingest --> raw Pandera checks --> clean --> ratios --> 70/15/15 split
application_test.csv   --> ingest --> unlabeled checks --> checksum only
                                                              |
                                                              v
                                                    holdout id lock
                                                    quality JSON
                                                    EDA figures
```

`application_test.csv` is the Kaggle competition file. It has no `TARGET` and is not the held-out evaluation set. The held-out set is 15% of `application_train.csv`, written to `data/processed/holdout_test.csv` and locked in `data/processed/test_lock.json`.

## What phase 1 does

- Loads CSVs from paths in `configs/data_config.yaml`.
- Records a SHA-256 checksum, shape, and duplicate identifier count.
- Validates raw and processed tables with Pandera.
- Replaces the `DAYS_EMPLOYED` sentinel `365243`, unknown gender `XNA`, and infinite values with missing.
- Drops repeated `SK_ID_CURR` values, keeping the first row.
- Adds ratios only from application-table columns.
- Splits with seed 42, stratified on `TARGET`, because the application table has no application timestamp.
- Writes quality reports and figures.
- Generates a separate synthetic applicant file for later UI and underwriting tests.

Cleaning does not impute and does not delete outliers. `build_unfitted_phase2_preprocessor` returns a sklearn `ColumnTransformer` that phase 1 does not fit.

## What later phases are for

- Phase 2: fit preprocessing on the training split only, then train and evaluate a default model. The holdout stays locked.
- A separate simulated policy engine, not the risk model, would recommend credit limits.
- Dashboards, explainability, fairness evaluation, and deployment are out of phase 1.

Protected columns (`CODE_GENDER`, family status, education, occupation, organization) stay on the saved tables for a future fairness check and are excluded from `default_predictive_features`. `EXT_SOURCE_*` is also excluded from that default list so an early model does not depend on the competition's external scores until that choice is reviewed.

## Local-first

No cloud service is required. Credentials are read from the environment and are not stored in the config. Large CSVs are gitignored.
