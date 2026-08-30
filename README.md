# Savings Propensity Model — Mibanco Hackathon

Propensity model to identify which of **Mibanco**'s informal micro-entrepreneur clients are most likely to grow their savings, built for a Mibanco hackathon by team **Statistical Strength** (José Carranza, Sofia Dextre, Cielo Lozada).

## Business context

Mibanco is a Peruvian microfinance bank. Every sol a client saves and deposits can be re-lent, so growing deposits funds growth in lending: on S/100 deposited at a ~8% passive rate and lent out at a ~15% active rate, the bank earns the spread, S/100 × (15% − 8%). The project's goal is to identify, among informal micro-entrepreneur clients, who is more likely to increase their savings capacity — so outreach can be targeted instead of blanket.

## Data

- `customers.csv` — ~152,000 client records (sex, age, department/province, formalization date, etc.).
- `balances.csv` — ~1.37M rows: monthly balance history per client across credit products (SME/micro/business loans, revolving and non-revolving consumer credit, mortgages, overdue balance — in soles and US dollars).
- `train.csv` / `test.csv` — client IDs with the savings-propensity `TARGET` label, used to build the modeling table.
- `train_3.xlsx` (91,183 rows) / `test_3.xlsx` (60,789 rows) — the resulting feature table: 90 columns of per-client aggregations (mean, trailing 3-period mean, max, min, median) of each balance variable, plus `TARGET`.

`customers.csv` is read as `ISO-8859-1` in the notebook (Spanish accented characters in the raw export).

## Approach

**Feature engineering**
- Merge the `TARGET` from `train`/`test` onto `customers`, then onto the `balances` history by client ID.
- IQR-based outlier trimming on age.
- Per-client, per-variable aggregations (mean, recent-3-period mean, max, min, median, mode) computed over each client's balance history, for every credit-line variable.
- Pairwise interaction terms and log-transforms across the numeric feature set.
- Per the accompanying presentation, this produced 668 candidate variables, later narrowed with Boruta (Random-Forest-based) feature selection.

**Modeling** (`Notebooks.ipynb`)
- Random Forest baseline, then `GridSearchCV`-tuned; feature importances used to shortlist variables via `SelectFromModel`.
- LightGBM trained on the selected features, evaluated by ROC AUC, with hyperparameter search (`num_leaves`, L1/L2 regularization, learning rate, tree depth) and a custom decision-threshold analysis.
- The presentation describes the delivered solution as an ensemble of LightGBM and XGBoost on top of this feature set; that ensembling stage isn't part of what's committed to this notebook.

**Results captured in the notebook**

| Model | Accuracy | Macro F1 |
|---|---|---|
| Random Forest (baseline, all features) | 0.846 | 0.503 |
| Random Forest (`GridSearchCV`-tuned) | – | 0.477 |

The target is heavily imbalanced (~15% positive class): the baseline recalls only 5% of clients who actually go on to increase their savings. That's the motivation for the feature-selection pass, the LightGBM stage with a tuned cutoff, and — per the presentation — the ensembled model in the final deliverable.

**Deployment & business strategy** (from `Presentation.pptx`)
- Target population: informal micro-entrepreneurs.
- Two models combine to drive action: this savings-propensity score, and a separate "contactability" model estimating who responds to outreach. Clients are ranked into deciles: top deciles get more frequent contact (e.g. daily calls or twice-weekly visits), lower deciles get none.
- Planned as a governed, fully automated production model, with monitoring of predictive stability, population stability, and feature stability over time.
- Recommended business actions: financial-education programs for entrepreneurs, savings incentives/bonuses, and simpler digital banking tools.

## Repository contents

| File | Description |
|---|---|
| `Notebooks.ipynb` | Data merge, feature engineering, and Random Forest / LightGBM modeling. |
| `Presentation.pptx` | Hackathon deck: business context, methodology, results, and rollout strategy. |
| `train_3.xlsx` / `test_3.xlsx` | Final 90-column feature table (aggregated balance features + `TARGET`). |

## Running it

The notebook is built for Google Colab (`google.colab.drive.mount`, then reading `customers.csv`, `balances.csv`, `train.csv`, `test.csv` from Google Drive) — those four source CSVs aren't included in this repo. To rerun, place them where the notebook expects them (or adjust the `os.chdir(...)` cell) and provide `train_3.xlsx` / `test_3.xlsx` as the pre-built feature table if skipping the aggregation step.

Key dependencies: `pandas`, `numpy`, `scikit-learn`, `imbalanced-learn` (SMOTE), `lightgbm`, `catboost`, `missingno`.
