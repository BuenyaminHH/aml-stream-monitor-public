
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# Projektverzeichnis bestimmen
ROOT = Path(__file__).resolve().parents[1]

# Trainiertes Modell laden
MODEL_PATH = ROOT / "models" / "aml_model_v2.joblib"
model = joblib.load(MODEL_PATH)

# FastAPI initialisieren
app = FastAPI(
    title="AML Stream Monitor",
    description="ML-basierte Analyse synthetischer Finanztransaktionen",
    version="0.1.0",
)

# Entscheidungsschwellenwert
# Auf Validierungsdaten anhand des F1-Scores ausgewählt
THRESHOLD = 0.45

# Eingabedaten definieren
class Transaction(BaseModel):
    transaction_id: str = Field(min_length=1)
    amount: float = Field(gt=0, allow_inf_nan=False)
    usual_amount: float = Field(gt=0, allow_inf_nan=False)
    hour: int = Field(ge=0, le=23)
    account_age_days: int = Field(ge=1)
    country_risk: Literal["low", "medium", "high"]
    new_recipient: int = Field(ge=0, le=1)
    transactions_24h: int = Field(ge=0)
    rapid_transactions: int = Field(ge=0)


FEATURES = [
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


@app.get("/")
def home():
    return {
        "service": "AML Stream Monitor",
        "status": "running",
        "model": "v2",
    }


@app.post("/predict")
def predict(transaction: Transaction):

    # Verhältnis automatisch berechnen
    amount_ratio = (
        transaction.amount / transaction.usual_amount
    )

    # Eingabedaten für das ML-Modell vorbereiten
    data = transaction.model_dump()
    data["amount_ratio"] = amount_ratio

    df = pd.DataFrame([data], columns=FEATURES)

    # Vorhersage durchführen
    risk_score = float(
        model.predict_proba(df)[0][1]
    )

    suspicious = risk_score >= THRESHOLD

    return {
        "transaction_id": transaction.transaction_id,
        "risk_score": round(risk_score, 4),
        "suspicious": bool(suspicious),
        "threshold": THRESHOLD,
    }
