
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def valid_transaction():
    return {
        "transaction_id": "TEST-001",
        "amount": 950.0,
        "usual_amount": 900.0,
        "hour": 14,
        "account_age_days": 2500,
        "country_risk": "low",
        "new_recipient": 0,
        "transactions_24h": 2,
        "rapid_transactions": 0,
    }


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_valid_transaction():
    response = client.post(
        "/predict",
        json=valid_transaction()
    )

    assert response.status_code == 200

    result = response.json()

    assert 0 <= result["risk_score"] <= 1
    assert isinstance(result["suspicious"], bool)
    assert result["transaction_id"] == "TEST-001"


def test_invalid_hour():
    transaction = valid_transaction()
    transaction["hour"] = 25

    response = client.post(
        "/predict",
        json=transaction
    )

    assert response.status_code == 422


def test_negative_amount():
    transaction = valid_transaction()
    transaction["amount"] = -500

    response = client.post(
        "/predict",
        json=transaction
    )

    assert response.status_code == 422


def test_invalid_country_risk():
    transaction = valid_transaction()
    transaction["country_risk"] = "unknown"

    response = client.post(
        "/predict",
        json=transaction
    )

    assert response.status_code == 422


def test_missing_required_field():
    transaction = valid_transaction()
    del transaction["amount"]

    response = client.post(
        "/predict",
        json=transaction
    )

    assert response.status_code == 422
