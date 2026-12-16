# CreditFlow AI

CreditFlow AI is a portfolio simulation of how a lender might score an application, estimate the chance of repayment difficulty, and later recommend a credit limit. It is not a legally compliant lending system.

Phase 1 is the data foundation only. It ingests the Home Credit Default Risk application tables, checks them, builds financial ratios from columns that actually exist, and writes a locked train / validation / holdout split. It does not train a model, serve an API, or decide a credit limit.

Historical repayment can support a risk model. It does not by itself say what credit limit to offer. Limit recommendations are reserved for a later simulated policy engine.

## Install

Python 3.12 is required.

```bash
python -m pip install -e ".[dev]"
```

## Run the pipeline

Put `application_train.csv` and `application_test.csv` in `data/raw/`. See [docs/dataset_card.md](docs/dataset_card.md) for the manual download. Then:

```bash
python scripts/prepare_data.py --config configs/data_config.yaml
```

If those files are missing, the command exits with code 2 and does not invent a dataset.

Optional Kaggle CLI download, only when `KAGGLE_USERNAME` and `KAGGLE_KEY` are set:

```bash
python scripts/download_home_credit.py --config configs/data_config.yaml
```

Synthetic applicants, kept out of the training tables:

```bash
python scripts/generate_synthetic.py --config configs/data_config.yaml
```

## Tests

```bash
ruff check .
pytest -v
```

Tests use small fixtures. They do not download Home Credit.

## Layout

- `src/creditflow/data/` ingestion, Pandera checks, cleaning, features, splits, synthetic applicants, EDA, pipeline
- `configs/data_config.yaml` paths, split seed, and columns kept out of the default predictor list
- `notebooks/01_exploratory_data_analysis.ipynb` exploratory analysis when the real file is present
- `docs/` architecture, data dictionary, dataset card, and the phase 1 report

## Phase boundary

Phase 2, after approval, is where imputers and scalers are fit on the training split and a default model is trained. Phase 1 only builds an unfitted sklearn preprocessor and never calls `fit`.
