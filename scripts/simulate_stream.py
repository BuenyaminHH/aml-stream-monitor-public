
from pathlib import Path
from datetime import datetime, timezone
import time

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "synthetic_transactions_v2.csv"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

API_URL = "http://127.0.0.1:8000/predict"

N_TRANSACTIONS = 20
INTERVAL_SECONDS = 1

df = pd.read_csv(DATA_FILE)

sample = df.sample(
    n=N_TRANSACTIONS,
    random_state=42
)

records = []

print("=== AML STREAM MONITORING ===")

for _, row in sample.iterrows():

    transaction = {
        "transaction_id": str(row["transaction_id"]),
        "amount": float(row["amount"]),
        "usual_amount": float(row["usual_amount"]),
        "hour": int(row["hour"]),
        "account_age_days": int(row["account_age_days"]),
        "country_risk": str(row["country_risk"]),
        "new_recipient": int(row["new_recipient"]),
        "transactions_24h": int(row["transactions_24h"]),
        "rapid_transactions": int(row["rapid_transactions"]),
    }

    timestamp = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()

    record = {
        "timestamp_utc": timestamp,
        "transaction_id": transaction["transaction_id"],
        "risk_score": None,
        "suspicious": None,
        "latency_ms": None,
        "status": "ERROR",
        "error": "",
    }

    try:
        response = requests.post(
            API_URL,
            json=transaction,
            timeout=5
        )
        response.raise_for_status()

        result = response.json()

        record["risk_score"] = result["risk_score"]
        record["suspicious"] = result["suspicious"]
        record["status"] = "SUCCESS"

        status = (
            "WARNUNG" if result["suspicious"] else "OK"
        )

        print(
            f"{status} | {result['transaction_id']} | "
            f"Score: {result['risk_score']:.4f}"
        )

    except (requests.RequestException, ValueError, KeyError) as error:
        record["error"] = str(error)
        print(f"FEHLER | {transaction['transaction_id']} | {error}")

    finally:
        record["latency_ms"] = round(
            (time.perf_counter() - start) * 1000, 2
        )

        records.append(record)

    time.sleep(INTERVAL_SECONDS)

# Ergebnisse dauerhaft speichern
monitoring = pd.DataFrame(records)

output_file = RESULTS_DIR / "stream_monitoring.csv"
monitoring.to_csv(output_file, index=False)

successful = monitoring["status"] == "SUCCESS"
alerts = monitoring["suspicious"].eq(True).sum()
errors = (~successful).sum()

print("\n=== MONITORING-ZUSAMMENFASSUNG ===")
print(f"Verarbeitet: {successful.sum()}")
print(f"Warnungen: {alerts}")
print(f"Fehler: {errors}")

if successful.any():
    print(
        "Durchschnittliche Antwortzeit:",
        round(monitoring.loc[
            successful, "latency_ms"
        ].mean(), 2),
        "ms"
    )

print(f"Monitoring gespeichert: {output_file}")
