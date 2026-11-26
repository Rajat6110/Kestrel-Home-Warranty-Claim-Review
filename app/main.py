"""
Kestrel Home — Warranty Claim Fraud Review Service (FastAPI).
Starts cleanly without paid API keys or raw operational CSVs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.scorer import KestrelFraudScorer

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_PATH = ROOT_DIR / "model" / "model_artifact.json"
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

scorer = KestrelFraudScorer(ARTIFACT_PATH)

app = FastAPI(
    title="Kestrel Home — Warranty Claim Fraud Triage",
    version="1.1.0",
    description="Single-claim fraud scoring, rupee-value triage, and investigator reason codes.",
)


class ClaimRequest(BaseModel):
    claim_id: str = Field("WC-NEW-001", description="Unique claim identifier")
    submitted_at: str = Field("2026-07-18 14:20", description="Submission timestamp (IST)")
    partner_id: str = Field("SP3160", description="Service partner ID")
    sku: str = Field("KH-AF-03", description="Product SKU")
    product_serial: str = Field("KH-504785631", description="Product serial number as typed")
    days_since_purchase: float = Field(95, ge=0, description="Days between purchase and claim")
    claim_amount_inr: float = Field(1995.0, ge=0, description="Claimed payout in INR")
    photo_attached: str = Field("N", description="Y or N")
    partner_inspected: str = Field("N", description="Y or N")
    claim_description: str = Field("motor not running", description="Fault description")
    inspector_note: Optional[str] = Field("", description="Inspector note if inspected")
    customer_prior_claims: int = Field(1, ge=0, description="Customer prior warranty claims")
    # Optional partner & product context (defaults to neutral priors if omitted)
    partner_onboarded_date: Optional[str] = Field("2025-12-27", description="Partner onboarding date YYYY-MM-DD")
    partner_type: Optional[str] = Field("authorised_service_centre", description="authorised_service_centre | franchise | freelance_technician")
    list_price_inr: Optional[float] = Field(8773.0, gt=0, description="Product MRP in INR")
    warranty_months: Optional[int] = Field(12, gt=0, description="Warranty duration in months")
    partner_postmay_known: Optional[int] = Field(12, ge=0, description="Partner labelled claims since May 2026")
    partner_postmay_frauds: Optional[int] = Field(4, ge=0, description="Partner confirmed frauds since May 2026")
    partner_prior_claims_known: Optional[int] = Field(25, ge=0, description="Partner all-time labelled claims")
    partner_prior_frauds: Optional[int] = Field(4, ge=0, description="Partner all-time confirmed frauds")
    partner_60d_claims: Optional[int] = Field(10, ge=1, description="Partner claims in last 60 days")
    partner_60d_under2k_claims: Optional[int] = Field(9, ge=0, description="Partner claims < ₹2,000 in last 60 days")
    partner_60d_1995_claims: Optional[int] = Field(3, ge=0, description="Partner claims at ₹1,995 in last 60 days")


@app.get("/health")
def health():
    return {"status": "ok", "model_version": scorer.art.get("version", "1.1.0"), "paid_api_required": False}


@app.post("/predict")
def predict_claim(claim: ClaimRequest):
    payload = claim.dict() if hasattr(claim, "dict") else claim.model_dump()
    return scorer.score(payload)


@app.get("/")
def serve_ui():
    return FileResponse(STATIC_INDEX)
