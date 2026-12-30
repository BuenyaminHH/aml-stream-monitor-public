
from pathlib import Path

import numpy as np
import pandas as pd

# Reproduzierbare Zufallszahlen
rng = np.random.default_rng(42)
N = 10_000

# Finanztransaktionen simulieren
amount = np.round(
    rng.lognormal(mean=7.0, sigma=1.1, size=N), 2
)
hour = rng.integers(0, 24, size=N)
account_age_days = rng.integers(1, 3651, size=N)

country_risk = rng.choice(
    ["low", "medium", "high"],
    size=N,
    p=[0.70, 0.20, 0.10]
)

new_recipient = rng.binomial(1, 0.25, size=N)
transactions_24h = rng.poisson(3, size=N)

# Risikomuster erzeugen
risk_points = (
    (amount > 10_000).astype(int)
    + np.isin(hour, [0, 1, 2, 3, 4]).astype(int)
    + (account_age_days < 30).astype(int)
    + (country_risk == "high").astype(int)
    + new_recipient
    + (transactions_24h > 7).astype(int)
)

# Synthetische Verdachtswahrscheinlichkeit
logits = -4.0 + 1.1 * risk_points
probability = 1 / (1 + np.exp(-logits))

# Synthetische Labels
suspicious = rng.binomial(1, probability)

# Datensatz zusammenstellen
df = pd.DataFrame({
    "transaction_id": [
        f"TX-{i:05d}" for i in range(1, N + 1)
    ],
    "amount": amount,
    "hour": hour,
    "account_age_days": account_age_days,
    "country_risk": country_risk,
    "new_recipient": new_recipient,
    "transactions_24h": transactions_24h,
    "suspicious": suspicious
})

# CSV-Datei speichern
project_root = Path(__file__).resolve().parents[1]
output_dir = project_root / "data"
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "synthetic_transactions.csv"
df.to_csv(output_file, index=False)

print(f"Datei gespeichert: {output_file}")
print(f"Transaktionen: {len(df)}")
print(f"Verdächtige Fälle: {df['suspicious'].sum()}")
print(f"Verdachtsanteil: {df['suspicious'].mean():.2%}")
print()
print(df.head())
