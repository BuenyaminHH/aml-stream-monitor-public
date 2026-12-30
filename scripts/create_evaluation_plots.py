
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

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

# Identische Datenaufteilung wie beim Training
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    stratify=y,
    random_state=42,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42,
)

model = joblib.load(
    ROOT / "models" / "aml_model_v2.joblib"
)

probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= 0.45).astype(int)

# 1. Modellvergleich auf Validierungsdaten
comparison = pd.read_csv(
    RESULTS / "model_comparison_v2.csv"
)

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(
    comparison["model"],
    comparison["average_precision"],
)

ax.bar_label(bars, fmt="%.4f", padding=4)
ax.set_ylim(
    0,
    max(comparison["average_precision"]) * 1.3
)
ax.set_ylabel("Average Precision")
ax.set_title("Modellvergleich – Validierungsdaten")

fig.tight_layout()
fig.savefig(
    RESULTS / "model_comparison_v2.png",
    dpi=200,
)
plt.close(fig)

# 2. Konfusionsmatrix auf Testdaten
matrix = confusion_matrix(
    y_test, predictions, labels=[0, 1]
)

fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["Unauffällig", "Verdächtig"],
).plot(ax=ax, cmap="Blues", colorbar=False)

ax.set_title("Konfusionsmatrix – Testdaten")
ax.set_xlabel("Modellentscheidung")
ax.set_ylabel("Tatsächliche Kennzeichnung")

fig.tight_layout()
fig.savefig(
    RESULTS / "confusion_matrix_v2.png",
    dpi=200,
)
plt.close(fig)

# 3. Precision-Recall-Kurve auf Testdaten
ap = average_precision_score(
    y_test, probabilities
)

fig, ax = plt.subplots(figsize=(8, 5))

PrecisionRecallDisplay.from_predictions(
    y_test,
    probabilities,
    ax=ax,
    name=f"Random Forest (AP = {ap:.4f})",
)

baseline = y_test.mean()
ax.axhline(
    baseline,
    linestyle="--",
    color="gray",
    label=f"Basisrate = {baseline:.3f}",
)

ax.set_title("Precision-Recall-Kurve – Testdaten")
ax.legend(loc="upper right")

fig.tight_layout()
fig.savefig(
    RESULTS / "precision_recall_v2.png",
    dpi=200,
)
plt.close(fig)

print("=== DIAGRAMME ERSTELLT ===")
print("1. results/model_comparison_v2.png")
print("2. results/confusion_matrix_v2.png")
print("3. results/precision_recall_v2.png")
print(f"Test Average Precision: {ap:.4f}")
print("Konfusionsmatrix:")
print(matrix)
