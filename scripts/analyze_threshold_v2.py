
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "data" / "synthetic_transactions_v2.csv"
)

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

_, X_temp, _, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    stratify=y,
    random_state=42,
)

X_val, _, y_val, _ = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42,
)

model = joblib.load(
    ROOT / "models" / "aml_model_v2.joblib"
)

probabilities = model.predict_proba(X_val)[:, 1]

results = []

for threshold in np.arange(0.05, 0.81, 0.05):
    predictions = (probabilities >= threshold).astype(int)

    results.append({
        "threshold": round(float(threshold), 2),
        "precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_val, predictions, zero_division=0
        ),
        "alerts": int(predictions.sum()),
    })

results_df = pd.DataFrame(results)

print("=== SCHWELLENWERTANALYSE V2 ===")
print(results_df.to_string(index=False))

best = results_df.loc[results_df["f1"].idxmax()]

print("\n=== BESTER F1-SCORE ===")
print(best.to_string())

output = ROOT / "results" / "threshold_comparison_v2.csv"
results_df.to_csv(output, index=False)

print("\nGespeichert:", output)
