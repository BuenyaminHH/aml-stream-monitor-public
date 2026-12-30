
from pathlib import Path

import numpy as np
import pandas as pd

# Reproduzierbare Datengenerierung
rng = np.random.default_rng(42)
N = 10_000

# 1. Typisches Transaktionsverhalten
usual_amount = rng.lognormal(
    mean=6.5, sigma=0.9, size=N
)

# Aktueller Betrag mit gelegentlichen Abweichungen
amount_ratio = rng.lognormal(
    mean=0.0, sigma=0.7, size=N
)

# Bei einigen Transaktionen starke Abweichungen
unusual_mask = rng.random(N) < 0.08
amount_ratio[unusual_mask] *= rng.uniform(
    3, 12, size=unusual_mask.sum()
)

amount = np.round(
    usual_amount * amount_ratio, 2
)

usual_amount = np.round(usual_amount, 2)

# 2. Weitere Transaktionsmerkmale
hour = rng.integers(0, 24, size=N)

account_age_days = rng.integers(
    1, 3651, size=N
)

country_risk = rng.choice(
    ["low", "medium", "high"],
    size=N,
    p=[0.70, 0.20, 0.10]
)

new_recipient = rng.binomial(
    1, 0.25, size=N
)

transactions_24h = rng.poisson(
    3, size=N
)

# Kurz aufeinanderfolgende Transaktionen
rapid_transactions = rng.poisson(
    1, size=N
)

burst_mask = rng.random(N) < 0.06
rapid_transactions[burst_mask] += rng.integers(
    4, 12, size=burst_mask.sum()
)

# 3. Kombination verschiedener Risikomerkmale
high_amount_ratio = amount_ratio > 5
night_transaction = np.isin(
    hour, [0, 1, 2, 3, 4]
)
new_account = account_age_days < 30
high_country_risk = country_risk == "high"
high_frequency = transactions_24h > 7
rapid_activity = rapid_transactions >= 5

risk_points = (
    high_amount_ratio.astype(int)
    + night_transaction.astype(int)
    + new_account.astype(int)
    + high_country_risk.astype(int)
    + new_recipient
    + high_frequency.astype(int)
    + rapid_activity.astype(int)
)

# Zusätzliche Risikowirkung bei Kombinationen
risk_interaction = (
    high_amount_ratio & rapid_activity
).astype(int)

# 4. Synthetische Labels probabilistisch erzeugen
logits = (
    -4.2
    + 1.2 * risk_points
    + 0.8 * risk_interaction
)

probability = 1 / (1 + np.exp(-logits))

suspicious = rng.binomial(
    1, probability
)

# 5. Datensatz erstellen
df = pd.DataFrame({
    "transaction_id": [
        f"TX-{i:05d}" for i in range(1, N + 1)
    ],
    "amount": amount,
    "usual_amount": usual_amount,
    "amount_ratio": np.round(amount_ratio, 4),
    "hour": hour,
    "account_age_days": account_age_days,
    "country_risk": country_risk,
    "new_recipient": new_recipient,
    "transactions_24h": transactions_24h,
    "rapid_transactions": rapid_transactions,
    "suspicious": suspicious
})

# 6. Version 2 separat speichern
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = (
    DATA_DIR / "synthetic_transactions_v2.csv"
)

df.to_csv(OUTPUT_FILE, index=False)

print("=== DATENGENERATOR VERSION 2 ===")
print(f"Transaktionen: {len(df)}")
print(f"Merkmale inklusive ID und Label: {len(df.columns)}")
print(f"Verdächtige Fälle: {df['suspicious'].sum()}")
print(f"Verdachtsanteil: {df['suspicious'].mean():.2%}")

print("\n=== DATENQUALITÄT ===")
print(f"Fehlende Werte: {df.isnull().sum().sum()}")
print(f"Doppelte IDs: {df['transaction_id'].duplicated().sum()}")
print(f"Negative oder null Beträge: {(df['amount'] <= 0).sum()}")

print("\n=== ERSTE FÜNF TRANSAKTIONEN ===")
print(df.head().to_string(index=False))

print(f"\nDatensatz gespeichert: {OUTPUT_FILE}")
