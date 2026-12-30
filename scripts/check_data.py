
from pathlib import Path
import pandas as pd

# Projektverzeichnis finden
project_root = Path(__file__).resolve().parents[1]
data_file = project_root / "data" / "synthetic_transactions.csv"

# Datensatz laden
df = pd.read_csv(data_file)

print("=== 1. ALLGEMEINE INFORMATIONEN ===")
print(f"Anzahl Transaktionen: {len(df)}")
print(f"Anzahl Merkmale: {len(df.columns)}")
print("\nSpalten:")
print(df.columns.tolist())

print("\n=== 2. FEHLENDE WERTE ===")
print(df.isnull().sum())

print("\n=== 3. DOPPELTE TRANSAKTIONS-IDs ===")
print(df["transaction_id"].duplicated().sum())

print("\n=== 4. KLASSENVERTEILUNG ===")
print(df["suspicious"].value_counts())
print("\nProzentuale Verteilung:")
print(df["suspicious"].value_counts(normalize=True) * 100)

print("\n=== 5. STATISTISCHE KENNZAHLEN ===")
print(df.describe(include="all").to_string())

print("\n=== 6. RISIKOMERKMALE ===")
print("\nDurchschnittlicher Transaktionsbetrag:")
print(df.groupby("suspicious")["amount"].mean())

print("\nVerteilung des Länderrisikos:")
print(pd.crosstab(
    df["country_risk"],
    df["suspicious"],
    normalize="columns"
).round(3))

print("\n=== 7. PLAUSIBILITÄT ===")

checks = {
    "Transaktionsbeträge positiv": (df["amount"] > 0).all(),
    "Uhrzeiten zwischen 0 und 23": df["hour"].between(0, 23).all(),
    "Kontoalter positiv": (df["account_age_days"] > 0).all(),
    "Labels nur 0 oder 1": df["suspicious"].isin([0, 1]).all(),
    "Transaktions-IDs eindeutig": df["transaction_id"].is_unique,
    "Keine fehlenden Werte": not df.isnull().any().any(),
}

for name, passed in checks.items():
    status = "OK" if passed else "FEHLER"
    print(f"{name}: {status}")

print("\n=== PRÜFUNG ABGESCHLOSSEN ===")
