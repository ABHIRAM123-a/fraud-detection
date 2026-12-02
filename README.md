# Fraud Detection

A machine learning project that predicts whether a financial transaction is **fraudulent or legitimate**. It includes an exploratory data analysis notebook and a **Streamlit web app** where you enter transaction details and get an instant prediction.

## Demo

Enter the transaction details in the app and click **Predict**. The app shows either:

- 🔴 *The transaction is predicted to be FRAUDULENT.*
- 🟢 *The transaction is predicted to be LEGITIMATE.*

## Dataset

The project uses a large simulated mobile-money transaction dataset (the PaySim-style fraud dataset).

| Property | Value |
|---|---|
| Rows | 6,362,620 |
| Columns | 11 |
| Fraudulent transactions | 8,213 (about 0.1%) |
| Missing values | None |

**Columns:** `step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud`, `isFlaggedFraud`

The CSV (about 470 MB) is **not included** in this repository because of GitHub's file size limit. Download it from Kaggle (search for "Fraud Detection Dataset" / "PaySim") and place it in the project folder as `AIML Dataset.csv`.

## Analysis highlights

The notebook (`analysis_model.ipynb`) covers:

- Class imbalance check: fraud is only about 0.1% of all transactions
- Transaction counts and fraud rate by type (`PAYMENT`, `CASH_OUT`, `CASH_IN`, `TRANSFER`, `DEBIT`)
- Amount distribution (log scale) and amount vs. fraud box plots
- Balance difference features for the origin and destination accounts
- Fraud activity over time (`step`)
- Top senders and receivers
- Correlation heatmap of the numeric features
- Pattern check for accounts emptied to zero after a `TRANSFER` or `CASH_OUT`

## Model

A scikit-learn `Pipeline` saved with `joblib` as `fraud_detection_model.pkl`:

- **Preprocessing:** `ColumnTransformer` with `StandardScaler` for numeric features and `OneHotEncoder` for the transaction type
- **Classifier:** Logistic Regression

**Input features:** `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`

Because fraud is so rare, accuracy alone is misleading. Judge the model with precision, recall, F1 and ROC-AUC.

## Project structure

```
fraud-detection/
├── analysis_model.ipynb         # EDA and model building
├── fraud_detection.py           # Streamlit app
├── fraud_detection_model.pkl    # Trained pipeline
├── requirements.txt             # Python dependencies
└── README.md
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/ABHIRAM123-a/fraud-detection.git
cd fraud-detection
```

### 2. Install dependencies

```bash
python3 -m pip install -r requirements.txt
```

### 3. Run the app

```bash
python3 -m streamlit run fraud_detection.py
```

Then open http://localhost:8501 in your browser.

### 4. (Optional) Run the notebook

Install the notebook packages, add `AIML Dataset.csv` to the folder, then open `analysis_model.ipynb` in VS Code or Jupyter:

```bash
python3 -m pip install ipykernel matplotlib seaborn
```

## Using the app

| Field | Description |
|---|---|
| Transaction Type | `CASH_OUT`, `PAYMENT`, `CASH_IN`, `TRANSFER` or `DEBIT` |
| Amount | Transaction amount |
| Old Balance Org | Sender balance before the transaction |
| New Balance Org | Sender balance after the transaction |
| Old Balance Dest | Receiver balance before the transaction |
| New Balance Dest | Receiver balance after the transaction |

## Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Streamlit, joblib

## Limitations

- The data is simulated, so results may not transfer directly to real-world transactions.
- The model is a baseline. Predictions should support, not replace, human review.
- The pickled model was saved with a specific scikit-learn version. If loading fails, install the same version used for training.

## Author

**Abhiram** · [GitHub](https://github.com/ABHIRAM123-a)
