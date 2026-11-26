"""Automated verification suite for Kestrel Home Warranty Claim Review service."""
import csv
from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app

ROOT = Path(__file__).resolve().parent.parent
client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["paid_api_required"] is False


def test_ui_serves():
    r = client.get("/")
    assert r.status_code == 200
    assert "Kestrel Home" in r.text
    assert "/predict" in r.text


def test_predict_high_risk_structuring():
    payload = {
        "claim_id": "WC-TEST-HIGH",
        "submitted_at": "2026-07-18 14:20",
        "partner_id": "SP3160",
        "sku": "KH-AF-03",
        "product_serial": "KH-504785631",
        "days_since_purchase": 95,
        "claim_amount_inr": 1995.0,
        "photo_attached": "N",
        "partner_inspected": "N",
        "claim_description": "motor not running",
        "customer_prior_claims": 1,
        "partner_onboarded_date": "2025-12-27",
        "partner_type": "authorised_service_centre",
        "list_price_inr": 8773.0,
        "warranty_months": 12,
        "partner_postmay_known": 10,
        "partner_postmay_frauds": 4,
        "partner_prior_claims_known": 25,
        "partner_prior_frauds": 4,
        "partner_60d_claims": 11,
        "partner_60d_under2k_claims": 10,
        "partner_60d_1995_claims": 3,
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    out = r.json()
    assert out["triage_action"] == "HOLD_FOR_REVIEW"
    assert out["fraud_probability"] > 0.40
    assert out["expected_net_savings_inr"] > 0
    assert any("1,995" in reason for reason in out["reasons"])
    assert out["normalized_serial"] == "KH504785631"


def test_predict_low_risk_routine():
    payload = {
        "claim_id": "WC-TEST-LOW",
        "submitted_at": "2026-08-22 11:10",
        "partner_id": "SP3033",
        "sku": "KH-MG-02",
        "product_serial": "KH449012883",
        "days_since_purchase": 210,
        "claim_amount_inr": 840.0,
        "photo_attached": "Y",
        "partner_inspected": "N",
        "claim_description": "blade jammed",
        "customer_prior_claims": 0,
        "partner_onboarded_date": "2023-08-18",
        "partner_type": "authorised_service_centre",
        "list_price_inr": 4599.0,
        "warranty_months": 12,
        "partner_postmay_known": 6,
        "partner_postmay_frauds": 0,
        "partner_prior_claims_known": 30,
        "partner_prior_frauds": 0,
        "partner_60d_claims": 3,
        "partner_60d_under2k_claims": 2,
        "partner_60d_1995_claims": 0,
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    out = r.json()
    assert out["triage_action"] == "AUTO_APPROVE"
    assert out["fraud_probability"] < 0.05
    assert out["expected_net_savings_inr"] < 0


def test_predictions_csv_contract():
    pred_path = ROOT / "predictions.csv"
    assert pred_path.exists(), "predictions.csv missing at repository root"
    with open(pred_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2252, f"Expected 2252 rows, got {len(rows)}"
    assert list(rows[0].keys()) == ["claim_id", "score"]
    scores = [float(r["score"]) for r in rows]
    assert min(scores) > 0.0 and max(scores) < 1.0


if __name__ == "__main__":
    test_health()
    test_ui_serves()
    test_predict_high_risk_structuring()
    test_predict_low_risk_routine()
    test_predictions_csv_contract()
    print("ALL 5 SERVICE & CONTRACT TESTS PASSED.")
