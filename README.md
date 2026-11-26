<<<<<<< HEAD
# Kestrel Home — Warranty Claim Fraud Triage Services

Pre-payout warranty fraud scoring, rupee-value triage, and investigator reason codes for Kestrel Home Appliances (Pune).

## Quick Start (Clean Machine, Zero Paid API Keys)

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- **Web UI (single screen):** Open `http://localhost:8000`
- **Health check:** `GET http://localhost:8000/health`
- **Single-claim prediction API:** `POST http://localhost:8000/predict`

### Example `curl` Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "claim_id": "WC712001",
    "submitted_at": "2026-07-18 14:20",
    "partner_id": "SP3160",
    "sku": "KH-AF-03",
    "product_serial": "KH-504785631",
    "days_since_purchase": 95,
    "claim_amount_inr": 1995,
    "photo_attached": "N",
    "partner_inspected": "N",
    "claim_description": "motor not running",
    "customer_prior_claims": 1,
    "partner_onboarded_date": "2025-12-27",
    "partner_type": "authorised_service_centre",
    "list_price_inr": 8773,
    "warranty_months": 12,
    "partner_postmay_known": 10,
    "partner_postmay_frauds": 4,
    "partner_60d_claims": 11,
    "partner_60d_under2k_claims": 10
  }'
```

### Run Automated Tests

```bash
PYTHONPATH=. python3 tests/test_service.py
```

## Repository Contents

| Path | Description |
|---|---|
| `predictions.csv` | Calibrated fraud probabilities for all 2,252 rows of `test_unlabelled.csv` (committed at repo root). |
| `memo.md` / `memo.pdf` | One-page non-technical executive memo for Ritu Deshpande. |
| `evidence.md` | Temporal validation, unseen-partner CV, slice error analysis, and expected test score. |
| `submission_form.md` | Complete draft responses for the submission form. |
| `app/main.py` | FastAPI service (`POST /predict`, `GET /health`, `GET /`). |
| `app/scorer.py` | Pure-NumPy dual-ensemble scorer + EV triage + plain-English reason generator. |
| `app/static/index.html` | Single-screen Investigation Desk UI calling `POST /predict`. |
| `model/model_artifact.json` | Trained model weights & decision trees (JSON; zero raw operational data). |
| `model/train.py` | Reproducible training & temporal validation pipeline. |
| `tests/test_service.py` | End-to-end API, UI, reason-code, and `predictions.csv` contract tests. |

## Operations Policy §10 — Data Handling Compliance

Per **Kestrel Operations Policy v4.1 §10**, raw customer and operational datasets (`train.csv`, `test_unlabelled.csv`, `partners.csv`, `products.csv`, `ops-policy.pdf`, `email-thread.txt`) are **excluded from this public repository** via `.gitignore`. Only `predictions.csv` (anonymous `claim_id, score` pairs, explicitly required at repo root) and aggregated model parameters (`model/model_artifact.json`) are committed.
=======
# Kestrel-Home-Warranty-Claim-Review
Kestrel Home Appliances, a Pune company selling air fryers, mixer-grinders, water purifiers, robot vacuums, cooktops, fans and heaters direct to consumers online and through about 380 service-partner outlets. Kestrel sells a 12-month standard warranty (24 months on some lines) and an optional Kestrel Shield plan.
>>>>>>> 50be9a5986915ed021efe0a8de6893a4a0ff0141
