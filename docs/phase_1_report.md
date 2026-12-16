# Phase 1 report

Implementation of the data foundation is complete. Validation against the real Home Credit files is not. Those files are not in `data/raw/`, Kaggle credentials are not set, and no download was claimed.

This report was written after the commands in the test section. It does not fill in unpublished competition statistics from memory.

## Completed work

- Package layout under `src/creditflow` for ingestion, Pandera validation, deterministic cleaning, financial features, a stratified split with a holdout lock, a separate synthetic applicant generator, reusable EDA, and the pipeline.
- Config at `configs/data_config.yaml`. No credentials in the config.
- CLI: `python scripts/prepare_data.py --config configs/data_config.yaml`.
- Optional download wrapper that reads `KAGGLE_USERNAME` and `KAGGLE_KEY` from the environment and refuses to run when they are missing.
- Synthetic CLI: `python scripts/generate_synthetic.py --config configs/data_config.yaml`.
- Notebook `notebooks/01_exploratory_data_analysis.ipynb`, which skips plots when the training file is absent.
- Tests, Ruff, and GitHub Actions CI.
- Docs: architecture, data dictionary, dataset card, and this report.

No model was trained. No API, UI, underwriting engine, or cloud deploy was added. Preprocessors are not fitted.

## Repository structure

```text
configs/data_config.yaml
data/{raw,interim,processed,synthetic}/
notebooks/01_exploratory_data_analysis.ipynb
src/creditflow/data/{ingestion,validation,preprocessing,features,splitting,synthetic,eda,pipeline}.py
scripts/{prepare_data,generate_synthetic,download_home_credit}.py
tests/data/
reports/{figures,data_quality}/
docs/{architecture,data_dictionary,dataset_card,phase_1_report}.md
.github/workflows/ci.yml
```

Generated CSVs, figures, and quality JSON are gitignored so a real run is not committed.

## Dataset statistics actually observed

None on the real Home Credit files.

`python scripts/prepare_data.py --config configs/data_config.yaml` exited 2 with:

`Missing labeled application_train.csv: /workspace/data/raw/application_train.csv ... No dataset was fabricated.`

The automated end-to-end test built a 200-row fixture shaped like the application table, plus a 40-row unlabeled fixture. That run is not a Home Credit result. It checked that the three split sizes sum to 200, that the holdout lock is written, and that quality JSON records `preprocessing_fitted: false`.

## Data quality findings

Not measured on the competition files. The cleaning rules, which tests exercise on fixtures, are:

- Exact duplicate rows are dropped.
- Repeated `SK_ID_CURR` keeps the first row.
- `DAYS_EMPLOYED` of `365243`, and any other positive employment-day value, becomes missing.
- `CODE_GENDER` of `XNA` becomes missing.
- Infinite numeric values become missing.
- Missing values are not imputed and outliers are not deleted.

## Engineered features

`AGE_YEARS`, `EMPLOYMENT_DURATION_YEARS`, `CREDIT_TO_INCOME`, `ANNUITY_TO_INCOME`, `CREDIT_TO_GOODS_PRICE`, `CREDIT_TO_ANNUITY`, `INCOME_PER_HOUSEHOLD_MEMBER`, `EMPLOYMENT_TO_AGE`.

Formulas are in `docs/data_dictionary.md`. Zero or missing denominators stay missing. Credit-to-income is not called debt-to-income. Credit score, monthly debt, and utilization are not added to the real-data tables.

## Dataset split sizes

Not measured on Home Credit. The configured split is 70% train, 15% validation, 15% holdout, seed 42, stratified on `TARGET`. The application table has no timestamp, so the split is not temporal. The unlabeled competition file is not part of the holdout.

## Generated artifacts

On a successful real-data run the pipeline writes:

- `data/interim/application_train_cleaned.csv`
- `data/processed/train.csv`, `validation.csv`, `holdout_test.csv`
- matching `*_ids.csv` manifests
- `data/processed/test_lock.json`
- `data/processed/pipeline_metadata.json`
- `reports/data_quality/raw_labeled_quality.json`
- `reports/data_quality/competition_test_quality.json`
- `reports/data_quality/processed_labeled_quality.json`
- figures under `reports/figures/`

Those files were not produced for the real dataset.

## Test results

`ruff check .` passed (`All checks passed!`).

`pytest -v` passed: 30 tests in 5.53s on Python 3.12.3. Coverage includes loading, missing files, malformed CSVs, missing columns, schema failures, duplicate ids, sentinel handling, ratio math, division by zero, leakage exclusions, a source scan that forbids `.fit`, split reproducibility and overlap, synthetic reproducibility, EDA figure writing, the fixture pipeline, the download script without credentials, and the synthetic CLI.

The EDA notebook was executed with the training file absent. It reported the blocker and did not write Home Credit plots.

## Commands

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest -v
python scripts/prepare_data.py --config configs/data_config.yaml
python scripts/generate_synthetic.py --config configs/data_config.yaml
```

## Limitations and blockers

- Real-data validation is blocked until `application_train.csv` and `application_test.csv` are in `data/raw/`.
- Kaggle requires an account and acceptance of the competition rules. This environment has neither credentials nor the files.
- Other Home Credit tables are not ingested.
- Protected attributes are excluded from the default predictor list, but proxies can remain in other columns.
- The sample is already-booked Home Credit loans, so it carries selection bias.
- Synthetic applicants are for later underwriting tests only. They have no default label and no recommended limit.

## Phase 2 readiness

The split, holdout lock, and unfitted preprocessor scaffold are in place, so phase 2 can fit imputers and scalers on the training split and train a default model. That work should wait until the real files are available and until phase 2 is approved. Phase 2 has not been started.
