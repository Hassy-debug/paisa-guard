# Paisa Guard

Fraud detection for mobile-money transfers, with a cost slider that moves the decision threshold and updates expected loss live.

**Live demo:** https://paisa-guard-ejddk9zpbcp23cxfax5xnc.streamlit.app/~/+/#paisa-guard (free Streamlit tier: it sleeps after inactivity, so the first load can take up to a minute)

## Problem

Only about 0.3% of mobile-money transfers are fraud, and blocking a genuine customer also costs money. A bank needs a decision rule, not just an accuracy score. This is a research demo on simulated data, not for real banking decisions.

## Approach

- **Data:** PaySim (Kaggle), filtered to TRANSFER and CASH_OUT, the only types containing fraud (2,770,409 rows, 0.30% fraud).
- **Split by time, not at random:** oldest 70% of the `step` (hour) column for training, next 15% for validation, newest 15% for testing. A random split would let the model learn from the future.
- **Leakage:** the columns `oldbalanceOrg` (sender's balance before) and `newbalanceOrig` (sender's balance after) give the label away. In 97.8% of fraud cases the amount equals the sender's entire balance, against 0% of normal transactions, because the simulator empties the account in fraud. They would not be reliable at the moment of a real decision, so the model uses only amount, transaction type and hour of day.
- **Models:** two baselines (an amount rule, and logistic regression) against LightGBM.
- **Decision rule:** the threshold is chosen on validation data to minimise expected cost, then applied to the test period.
- **Drift panel:** PSI of recent data against the training data, with a retraining trigger at 0.25.

## Results (test period, time-based split)

| Method | PR-AUC |
|---|---|
| No skill (fraud rate) | 0.0098 |
| Amount rule (baseline 1) | 0.122 |
| Logistic regression (baseline 2) | 0.074 |
| **LightGBM** | **0.399** |

Recall at a 1% false-positive rate: **48.4%**. With a missed fraud costing 100 times a blocked customer, the expected loss per transaction is 0.499, against 0.983 if nothing is flagged.

**Ablation (validation PR-AUC):**

| Version | PR-AUC |
|---|---|
| Amount, type, hour | 0.337 |
| Without hour | 0.166 |
| With a balance leak feature | 0.996 (meaningless, see leakage above) |

## How to run

```
pip install -r requirements.txt kagglehub
python download_data.py
streamlit run app.py
```
To run the tests: `pip install pytest` then `pytest`

Training and evaluation are in `01_exploration.ipynb` (run on Google Colab). The model and small data files the app needs are in `artifacts/`. The raw dataset is not committed.

## What failed

- **Logistic regression did worse than a simple amount rule on the test period** (0.074 against 0.122), so it is a weak baseline here.
- **The threshold chosen on validation may not suit the test period.** Fraud is about 7 times more common in test (0.98%) than in validation (0.14%).
- **The model leans heavily on hour of day.** Removing it halves validation PR-AUC (0.337 to 0.166). This is probably a pattern from the simulator, not real behaviour.
- **First deployment failed** with a missing-module error, caused by pinned library versions and a very new Python version on the host. Changing the Python version fixed it.
- **Kaggle download returned 403** until an API token was added, and several typos in the code caused errors along the way.
- The app first failed to open on a phone (HTTP 400) until it was tested in a fresh browser.

## Limitations

See the Limitations tab in the app. In short: the data is simulated, the model uses only three features, it covers only TRANSFER and CASH_OUT, and fraud rates shift over time.
