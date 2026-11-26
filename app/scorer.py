"""
Kestrel Home Warranty Fraud Scorer & Human-Readable Reason Engine.
Zero paid API keys. Pure NumPy + JSON model artifact.
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

POST_MAY_DT = datetime(2026, 5, 1)
NEW_PARTNER_NOV25 = datetime(2025, 11, 1)
GOODWILL_COST_INR = 380.0


def _sigmoid(x: float) -> float:
    x = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def _parse_date(val: Any, default: datetime) -> datetime:
    if not val:
        return default
    s = str(val).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s[:19], fmt)
        except ValueError:
            continue
    return default


def _eval_tree(node: Dict[str, Any], x: np.ndarray) -> float:
    while "leaf" not in node:
        if x[node["feat"]] <= node["thr"]:
            node = node["left"]
        else:
            node = node["right"]
    return float(node["leaf"])


class KestrelFraudScorer:
    def __init__(self, artifact_path: str | Path):
        with open(artifact_path, "r", encoding="utf-8") as f:
            self.art = json.load(f)
        self.feature_cols: List[str] = self.art["feature_cols"]
        self.unseen_cols: List[str] = self.art["unseen_cols"]
        self.goodwill_cost: float = float(self.art.get("goodwill_cost_inr", GOODWILL_COST_INR))
        self.bw = self.art["blend_weights"]

        self.lr_mean = np.array(self.art["lr"]["mean"], dtype=float)
        self.lr_std = np.array(self.art["lr"]["std"], dtype=float)
        self.lr_w = np.array(self.art["lr"]["w"], dtype=float)
        self.lr_b = float(self.art["lr"]["b"])

        self.u_lr_mean = np.array(self.art["unseen_lr"]["mean"], dtype=float)
        self.u_lr_std = np.array(self.art["unseen_lr"]["std"], dtype=float)
        self.u_lr_w = np.array(self.art["unseen_lr"]["w"], dtype=float)
        self.u_lr_b = float(self.art["unseen_lr"]["b"])

    def _featurize(self, rec: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, Any]]:
        dt = _parse_date(rec.get("submitted_at"), datetime(2026, 7, 15, 12, 0))
        onb_dt = _parse_date(rec.get("partner_onboarded_date") or rec.get("onboarded_date"), datetime(2023, 6, 1))

        amt = float(rec.get("claim_amount_inr", 0.0))
        list_price = max(1.0, float(rec.get("list_price_inr", 5500.0)))
        warranty_months = max(1.0, float(rec.get("warranty_months", 12.0)))
        days_since = max(0.0, float(rec.get("days_since_purchase", 120.0)))
        prior_claims = max(0.0, float(rec.get("customer_prior_claims", 0.0)))
        photo_attached = str(rec.get("photo_attached", "Y")).strip().upper()
        partner_inspected = str(rec.get("partner_inspected", "N" if amt < 2000 else "Y")).strip().upper()
        serial = str(rec.get("product_serial", "")).strip()
        partner_type = str(rec.get("partner_type", "authorised_service_centre")).strip().lower()

        # Optional partner rolling/historical context (defaults to neutral priors if omitted)
        p_all_known = max(0.0, float(rec.get("partner_prior_claims_known", 0.0)))
        p_all_fraud = max(0.0, float(rec.get("partner_prior_frauds", 0.0)))
        p_pm_known = max(0.0, float(rec.get("partner_postmay_known", 0.0)))
        p_pm_fraud = max(0.0, float(rec.get("partner_postmay_frauds", 0.0)))

        # Rolling 60-day behavioral velocity (defaults to typical clean partner ~1.8 claims/30d)
        p_60d_claims = max(1.0, float(rec.get("partner_60d_claims", 3.0)))
        p_60d_under2k = float(rec.get("partner_60d_under2k_claims", 2.0 if amt < 2000 else 1.0))
        p_60d_1995 = float(rec.get("partner_60d_1995_claims", 1.0 if amt == 1995.0 else 0.0))

        partner_age_days = max(0.0, float((dt - onb_dt).days))
        active_days = max(14.0, min(60.0, partner_age_days if partner_age_days > 0 else 60.0))
        p_60d_under2k_vel = (p_60d_under2k / active_days) * 30.0
        p_60d_under2k_share = (p_60d_under2k + 0.70 * 2.0) / (p_60d_claims + 2.0)
        p_60d_1995_share = (p_60d_1995 + 0.04 * 3.0) / (p_60d_claims + 3.0)

        p_all_fraud_rate = (p_all_fraud + 0.012 * 6.0) / (p_all_known + 6.0)
        p_pm_fraud_rate = (p_pm_fraud + 0.025 * 3.0) / (p_pm_known + 3.0)
        p_pm_has_fraud = 1.0 if p_pm_fraud >= 1.0 else 0.0

        is_under_2000 = 1.0 if amt < 2000.0 else 0.0
        is_1995 = 1.0 if abs(amt - 1995.0) < 0.01 else 0.0
        is_near_2000 = 1.0 if (1900.0 <= amt < 2000.0) else 0.0
        amt_ratio = min(2.0, amt / list_price)
        days_ratio = min(2.0, days_since / (warranty_months * 30.0))
        photo_missing = 1.0 if photo_attached == "N" else 0.0
        not_inspected = 1.0 if partner_inspected == "N" else 0.0
        is_new_nov25 = 1.0 if onb_dt >= NEW_PARTNER_NOV25 else 0.0
        is_new_may26 = 1.0 if onb_dt >= POST_MAY_DT else 0.0

        feats = {
            "is_under_2000": is_under_2000,
            "is_1995": is_1995,
            "is_near_2000": is_near_2000,
            "log_amount": math.log1p(max(0.0, amt)),
            "amt_to_list_ratio": amt_ratio,
            "days_to_warranty_ratio": days_ratio,
            "photo_missing": photo_missing,
            "not_inspected": not_inspected,
            "uninspected_under_2k": is_under_2000 * not_inspected,
            "prior_claims_clip": min(5.0, prior_claims),
            "serial_has_dash": 1.0 if "-" in serial else 0.0,
            "log_partner_age": math.log1p(partner_age_days),
            "is_new_partner_nov25": is_new_nov25,
            "is_new_partner_may26": is_new_may26,
            "pt_asc": 1.0 if partner_type == "authorised_service_centre" else 0.0,
            "pt_franchise": 1.0 if partner_type == "franchise" else 0.0,
            "p_all_fraud_rate": p_all_fraud_rate,
            "p_pm_fraud_rate": p_pm_fraud_rate,
            "p_pm_has_fraud": p_pm_has_fraud,
            "p_pm_fraud_log": math.log1p(p_pm_fraud),
            "p_60d_under2k_vel": p_60d_under2k_vel,
            "p_60d_under2k_share": p_60d_under2k_share,
            "p_60d_1995_share": p_60d_1995_share,
            "u2k_x_pm_fraud_rate": is_under_2000 * p_pm_fraud_rate,
            "u2k_x_pm_has_fraud": is_under_2000 * p_pm_has_fraud,
            "u2k_x_new_vel": is_under_2000 * is_new_nov25 * p_60d_under2k_vel,
            "u2k_x_new_share": is_under_2000 * is_new_nov25 * p_60d_under2k_share,
            "u2k_x_1995": is_under_2000 * is_1995,
            "u2k_x_new_partner": is_under_2000 * is_new_nov25,
            "high_amt_x_old_fraud_rate": (1.0 - is_under_2000) * p_all_fraud_rate * amt_ratio,
            "high_amt_x_ratio": (1.0 - is_under_2000) * amt_ratio,
        }
        ctx = {
            "amt": amt,
            "list_price": list_price,
            "amt_ratio": amt_ratio,
            "photo_missing": photo_missing > 0,
            "not_inspected": not_inspected > 0,
            "is_under_2000": is_under_2000 > 0,
            "is_1995": is_1995 > 0,
            "is_near_2000": is_near_2000 > 0,
            "p_pm_known": p_pm_known,
            "p_pm_fraud": int(p_pm_fraud),
            "p_all_fraud": int(p_all_fraud),
            "p_60d_under2k_vel": p_60d_under2k_vel,
            "p_60d_under2k_share": p_60d_under2k_share,
            "is_new_nov25": is_new_nov25 > 0,
            "prior_claims": int(prior_claims),
            "serial_norm": re.sub(r"[^A-Z0-9]", "", serial.upper()),
        }
        return feats, ctx

    def _build_reasons(self, ctx: Dict[str, Any], prob: float, ev: float) -> List[str]:
        reasons: List[str] = []
        if ctx["is_1995"]:
            reasons.append(
                "Claim amount is ₹1,995 — structured ₹5 below the ₹2,000 auto-approval inspection cutoff."
            )
        elif ctx["is_near_2000"]:
            reasons.append(
                f"Claim amount (₹{ctx['amt']:,.0f}) sits just under the ₹2,000 no-inspection threshold."
            )

        if ctx["p_pm_fraud"] > 0 and ctx["is_under_2000"]:
            reasons.append(
                f"Partner has {ctx['p_pm_fraud']} confirmed post-May fraud claim(s) and submitted another uninspected claim under ₹2,000."
            )
        elif ctx["p_pm_fraud"] > 0:
            reasons.append(
                f"Partner has {ctx['p_pm_fraud']} confirmed post-May fraud claim(s) on file."
            )
        elif ctx["p_all_fraud"] >= 2:
            reasons.append(
                f"Partner has {ctx['p_all_fraud']} historical confirmed fraud claims prior to May 2026."
            )

        if ctx["is_under_2000"] and ctx["p_60d_under2k_vel"] >= 3.2:
            reasons.append(
                f"Elevated sub-₹2,000 claim velocity ({ctx['p_60d_under2k_vel']:.1f} claims/30 days vs ~1.8 typical partner baseline)."
            )
        elif ctx["is_new_nov25"] and ctx["is_under_2000"] and ctx["p_60d_under2k_share"] >= 0.85:
            reasons.append(
                f"Recently onboarded outlet with {ctx['p_60d_under2k_share']*100:.0f}% of recent claims falling under the ₹2,000 auto-approval cap."
            )

        if not ctx["is_under_2000"] and ctx["amt_ratio"] >= 0.60:
            reasons.append(
                f"High claim-to-list-price ratio ({ctx['amt_ratio']*100:.0f}% of ₹{ctx['list_price']:,.0f} MRP)."
            )

        if ctx["photo_missing"]:
            reasons.append("No fault photo attached with the submission.")

        if ctx["prior_claims"] >= 2:
            reasons.append(f"Customer has {ctx['prior_claims']} prior warranty claims on record.")

        if not reasons:
            if prob < 0.05:
                reasons.append("No threshold structuring, partner fraud history, or abnormal claim velocity detected.")
            else:
                reasons.append("Moderate composite risk from claim amount, inspection status, and partner profile.")

        # Always add a concise rupee-economics summary as the final reason
        if ev > 0:
            reasons.append(
                f"Holding for review has positive expected net value (+₹{ev:,.0f} after ₹{self.goodwill_cost:,.0f} goodwill risk)."
            )
        else:
            reasons.append(
                f"Expected fraud loss is below the ₹{self.goodwill_cost:,.0f} customer goodwill cost of holding this claim (net ₹{ev:,.0f})."
            )
        return reasons

    def score(self, record: Dict[str, Any]) -> Dict[str, Any]:
        feats, ctx = self._featurize(record)
        x_main = np.array([feats[c] for c in self.feature_cols], dtype=float)
        x_unseen = np.array([feats[c] for c in self.unseen_cols], dtype=float)

        # Main LR
        z_lr = float(np.dot((x_main - self.lr_mean) / self.lr_std, self.lr_w) + self.lr_b)
        p_lr = _sigmoid(z_lr)

        # Main GBDT
        f_gb = float(self.art["gbdt"]["base_score"])
        gb_lr = float(self.art["gbdt"]["lr"])
        for t in self.art["gbdt"]["trees"]:
            f_gb += gb_lr * _eval_tree(t, x_main)
        p_gb = _sigmoid(f_gb)

        p_main = self.bw["main_lr"] * p_lr + self.bw["main_gbdt"] * p_gb

        # Cold-partner behavioral branch (when partner has 0 post-May labelled history & onboarded >= Nov 2025)
        is_cold = (ctx["p_pm_known"] == 0) and ctx["is_new_nov25"]
        if is_cold:
            z_ulr = float(np.dot((x_unseen - self.u_lr_mean) / self.u_lr_std, self.u_lr_w) + self.u_lr_b)
            p_ulr = _sigmoid(z_ulr)
            f_ugb = float(self.art["unseen_gbdt"]["base_score"])
            ugb_lr = float(self.art["unseen_gbdt"]["lr"])
            for t in self.art["unseen_gbdt"]["trees"]:
                f_ugb += ugb_lr * _eval_tree(t, x_unseen)
            p_ugb = _sigmoid(f_ugb)
            p_unseen = self.bw["unseen_lr"] * p_ulr + self.bw["unseen_gbdt"] * p_ugb
            share = self.bw["cold_partner_unseen_share"]
            prob = (1.0 - share) * p_main + share * p_unseen
        else:
            prob = p_main

        prob = max(0.0001, min(0.9999, float(prob)))
        amt = ctx["amt"]
        ev = prob * amt - (1.0 - prob) * self.goodwill_cost
        break_even_p = self.goodwill_cost / (amt + self.goodwill_cost) if (amt + self.goodwill_cost) > 0 else 1.0

        if ev > 0:
            action = "HOLD_FOR_REVIEW"
            next_step = "Route to Investigation Desk (verify invoice, serial plate photo, and customer callback before payout)."
        else:
            action = "AUTO_APPROVE"
            next_step = "Approve payout under normal SLA; log for monthly partner velocity monitoring."

        if prob >= 0.35:
            band = "HIGH"
        elif prob >= 0.12 or ev > 0:
            band = "MEDIUM"
        else:
            band = "LOW"

        return {
            "claim_id": str(record.get("claim_id", "UNKNOWN")),
            "fraud_probability": round(prob, 4),
            "risk_band": band,
            "triage_action": action,
            "expected_net_savings_inr": round(ev, 2),
            "break_even_probability": round(break_even_p, 4),
            "normalized_serial": ctx["serial_norm"],
            "reasons": self._build_reasons(ctx, prob, ev),
            "recommended_next_step": next_step,
            "model_version": self.art.get("version", "1.1.0"),
        }
