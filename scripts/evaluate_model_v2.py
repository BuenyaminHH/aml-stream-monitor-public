
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "synthetic_transactions_v2.csv"
MODEL_FILE = ROOT / "models" / "aml_model_v2.joblib"

df = pd.read_csv(DATA_FILE)

features = [
    "amount",
    "usual_amount",
    "amount_ratio",
    "hour",
    "account_age_days",
    "country_risk",
    "new_recipient",
    "transactions_24h",
    "rapid_transactions",
]

X = df[features]
y = df["suspicious"]

# Dieselbe Aufteilung wie beim ursprünglichen Training
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    stratify=y,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42
)

# Bereits gespeichertes Modell laden
model = joblib.load(MODEL_FILE)

probabilities = model.predict_proba(X_test)[:, 1]

# Derselbe Schwellenwert wie in unserer API
threshold = 0.45
predictions = (probabilities >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

print("=== MODELLBEWERTUNG V2 ===")
print("Modell:", type(model.named_steps["classifier"]).__name__)
print("Testdatensaetze:", len(X_test))

print("\n=== KENNZAHLEN ===")
print("Average Precision:", round(
    average_precision_score(y_test, probabilities), 4
))
print("Precision:", round(
    precision_score(y_test, predictions, zero_division=0), 4
))
print("Recall:", round(
    recall_score(y_test, predictions, zero_division=0), 4
))
print("F1-Score:", round(
    f1_score(y_test, predictions, zero_division=0), 4
))

print("\n=== KONFUSIONSMATRIX ===")
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)
