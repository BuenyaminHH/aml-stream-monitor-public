
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score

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

# Risikoregeln aus dem Datengenerator rekonstruieren
high_amount = df["amount_ratio"] > 5
night = df["hour"].isin([0, 1, 2, 3, 4])
new_account = df["account_age_days"] < 30
high_country = df["country_risk"] == "high"
high_frequency = df["transactions_24h"] > 7
rapid = df["rapid_transactions"] >= 5

risk_points = (
    high_amount.astype(int)
    + night.astype(int)
    + new_account.astype(int)
    + high_country.astype(int)
    + df["new_recipient"]
    + high_frequency.astype(int)
    + rapid.astype(int)
)

interaction = (high_amount & rapid).astype(int)

logits = -4.2 + 1.2 * risk_points + 0.8 * interaction
generator_probability = 1 / (1 + np.exp(-logits))

# Dieselbe Testaufteilung wie beim Training
indices = np.arange(len(df))

_, temp_idx = train_test_split(
    indices,
    test_size=0.30,
    stratify=df["suspicious"],
    random_state=42,
)

_, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    stratify=df.iloc[temp_idx]["suspicious"],
    random_state=42,
)

y_test = df.iloc[test_idx]["suspicious"]

model = joblib.load(
    ROOT / "models" / "aml_model_v2.joblib"
)

ml_scores = model.predict_proba(
    df.iloc[test_idx][features]
)[:, 1]

rule_scores = generator_probability.iloc[
    test_idx
].to_numpy()

print("=== DATENGENERATOR-ANALYSE ===")
print("Testdatensaetze:", len(test_idx))
print("Positive Basisrate:", round(y_test.mean(), 4))

print(
    "Average Precision Random Forest:",
    round(average_precision_score(y_test, ml_scores), 4)
)

print(
    "Average Precision Generatorregeln:",
    round(average_precision_score(y_test, rule_scores), 4)
)

print(
    "Mittlere Generatorwahrscheinlichkeit:",
    round(generator_probability.mean(), 4)
)

print("\n=== RISIKOPUNKTE UND LABELS ===")
summary = pd.DataFrame({
    "risk_points": risk_points,
    "suspicious": df["suspicious"],
}).groupby("risk_points")["suspicious"].agg(
    ["count", "sum", "mean"]
)

print(summary.to_string())
