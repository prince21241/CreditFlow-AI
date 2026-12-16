# Dataset card

## Summary

The phase 1 training source is the Home Credit Default Risk competition application tables.

- Source: https://www.kaggle.com/competitions/home-credit-default-risk/data
- Files: `application_train.csv` (labeled), `application_test.csv` (unlabeled competition test)
- Identifier: `SK_ID_CURR`
- Label: `TARGET` on the training file only

## How to obtain it

1. Open the competition data page and sign in to Kaggle.
2. Accept the competition rules. The files stay locked until you do.
3. Download `application_train.csv` and `application_test.csv`.
4. Place both files in `data/raw/` without renaming them.
5. Run `python scripts/prepare_data.py --config configs/data_config.yaml`.

If the Kaggle CLI is installed and `KAGGLE_USERNAME` plus `KAGGLE_KEY` are set in the environment, `python scripts/download_home_credit.py --config configs/data_config.yaml` can download those two files. The script exits 2 when either variable is missing. It does not read credentials from the repository.

This environment does not have the files or the credentials. The pipeline reports that blocker and stops.

## License and redistribution

The files are distributed by Kaggle under the Home Credit Default Risk competition rules. This repository does not commit them. Do not commit raw exports, credentials, or a filled `.env`.

## Label

From `HomeCredit_columns_description.csv`:

> Target variable (1 - client with payment difficulties: he/she had late payment more than X days on at least one of the first Y installments of the loan in our sample, 0 - all other cases)

X and Y are not numeric in that description. Do not treat `TARGET` as a named horizon such as 90 days past due unless a source states those numbers.

`TARGET` means the loan was in the sample and the client met that payment-difficulty definition. It is a historical repayment outcome. It is not an optimal credit limit.

## What the competition test file is

`application_test.csv` has the same application features and no `TARGET`. It is not used to score a model. The evaluation holdout is cut from `application_train.csv`.

## Limitations

- One row is one loan in Home Credit's sample, not a random draw of all borrowers.
- Approvals and product rules already shaped who is in the file, so the label carries historical selection bias.
- Many columns are missing. Phase 1 leaves them missing.
- `DAYS_EMPLOYED` uses `365243` as a sentinel in public descriptions of this table. Those cells become missing.
- `CODE_GENDER` can be `XNA`. Those cells become missing. Gender stays out of the default predictor list.
- Bureau, previous-application, and installment tables are not loaded in phase 1.
- No row counts in this document were measured from a local copy of the competition files.

## Composition of the synthetic file

Synthetic applicants are generated locally, labeled `synthetic`, and stored under `data/synthetic/`. They are not part of this dataset card's training source.
