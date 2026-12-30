
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "data" / "synthetic_transactions.csv"
)

model = joblib.load(
    ROOT / "models" / "aml_model.joblib"
)

features = [
    "amount",
    "hour",
    "account_age_days",
    "country_risk",
    "new_recipient",
    "transactions_24h",
]

X = df[features]
y = df["suspicious"]

# Gleiche Aufteilung wie beim Training
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=42,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42,
)

# Nur Validierungsdaten verwenden
probabilities = model.predict_proba(X_val)[:, 1]

results = []

for threshold in np.arange(0.05, 0.51, 0.05):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    results.append({
        "threshold": round(float(threshold), 2),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
    })

results_df = pd.DataFrame(results)

print("=== SCHWELLENWERTVERGLEICH ===")
print(results_df.to_string(index=False))

# Vergleichsübersicht speichern
output_file = ROOT / "results" / "threshold_comparison.csv"
results_df.to_csv(output_file, index=False)

print(f"\nErgebnisse gespeichert: {output_file}")
