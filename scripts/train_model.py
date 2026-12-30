
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Projektverzeichnis
ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "synthetic_transactions_v2.csv"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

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

# 70 % Training, 15 % Validierung, 15 % Test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42,
)

print("=== DATENAUFTEILUNG ===")
print(f"Training: {len(X_train)}")
print(f"Validierung: {len(X_val)}")
print(f"Test: {len(X_test)}")

numeric_features = [
    "amount",
    "usual_amount",
    "amount_ratio",
    "hour",
    "account_age_days",
    "new_recipient",
    "transactions_24h",
    "rapid_transactions",
]

categorical_features = ["country_risk"]

def create_pipeline(model):
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                numeric_features,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", model),
    ])

models = {
    "Logistic Regression": create_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
    ),
    "Random Forest": create_pipeline(
        RandomForestClassifier(
            n_estimators=100,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    ),
}

# Modelle trainieren und validieren
results = []

for name, model in models.items():
    print(f"\n=== {name} ===")

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = model.predict(X_val)

    ap = average_precision_score(y_val, probabilities)

    print(f"Average Precision (PR-AUC): {ap:.4f}")
    print(classification_report(
        y_val, predictions, zero_division=0
    ))
    print("Confusion Matrix:")
    print(confusion_matrix(y_val, predictions))

    results.append({
        "model": name,
        "average_precision": ap,
    })

# Ergebnisse speichern
results_df = pd.DataFrame(results)
results_df.to_csv(
    RESULTS_DIR / "model_comparison_v2.csv",
    index=False,
)

# Bestes Modell anhand der Validierungs-PR-AUC
best_name = results_df.sort_values(
    "average_precision", ascending=False
).iloc[0]["model"]

best_model = models[best_name]

joblib.dump(
    best_model,
    MODEL_DIR / "aml_model_v2.joblib",
)

print("\n=== MODELLAUSWAHL ===")
print(f"Ausgewähltes Modell: {best_name}")
print("Modell gespeichert: models/aml_model.joblib")

# Einmalige abschließende Bewertung auf Testdaten
test_probabilities = best_model.predict_proba(X_test)[:, 1]
test_predictions = best_model.predict(X_test)

print("\n=== ABSCHLIESSENDER TEST ===")
print(
    "Test Average Precision:",
    round(
        average_precision_score(y_test, test_probabilities),
        4,
    ),
)
print(classification_report(
    y_test, test_predictions, zero_division=0
))
print("Confusion Matrix:")
print(confusion_matrix(y_test, test_predictions))
