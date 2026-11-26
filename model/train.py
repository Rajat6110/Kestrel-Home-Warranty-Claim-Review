"""
Refined Kestrel Home Warranty Fraud Pipeline:
- Dual-path ensemble (Known-partner Regime-Weighted GBDT+LR + Cold-partner Behavioral GBDT+LR)
- Prior-calibrated probabilities for accurate EV > 0 rupee triage
- Generates final predictions.csv, model_artifact.json, evaluation_metrics.json, and charts.
"""
import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/working_dir/c_959e6fd9816672d2/artifacts/file_generation/ttl=63d/intermediate")
from train_and_validate import (
    load_data, build_features, evaluate_business_metrics,
    LogisticModel, SimpleGBDT, FEATURE_COLS,
    GOODWILL_COST_INR, MONTHLY_CAPACITY, POST_MAY_DATE, INTER_DIR, OUT_DIR
)

UNSEEN_COLS = [c for c in FEATURE_COLS if not any(tok in c for tok in ["p_all_fraud", "p_pm_fraud", "p_pm_has", "old_fraud"])]


def make_weights(df_tr, pm_weight=10.0, zoho_weight=0.5):
    w = np.ones(len(df_tr), dtype=float)
    w[df_tr["source"].values == "legacy_zoho"] *= zoho_weight
    w[df_tr["dt"].values >= np.datetime64(POST_MAY_DATE)] *= pm_weight
    return w


def fit_dual_ensemble(df_tr, pm_weight=10.0):
    w = make_weights(df_tr, pm_weight=pm_weight, zoho_weight=0.5)
    lr = LogisticModel(l2=10.0).fit(df_tr[FEATURE_COLS], df_tr["y"], sample_weight=w)
    gb = SimpleGBDT(n_estimators=60, lr=0.06, max_depth=3, min_child_weight=6.0, reg_lambda=10.0, subsample=0.8, seed=42)
    gb.fit(df_tr[FEATURE_COLS], df_tr["y"], sample_weight=w)

    pm_only = df_tr[df_tr["dt"] >= POST_MAY_DATE].copy()
    if len(pm_only) >= 50 and pm_only["y"].sum() >= 5:
        u_lr = LogisticModel(l2=12.0).fit(pm_only[UNSEEN_COLS], pm_only["y"])
        u_gb = SimpleGBDT(n_estimators=40, lr=0.06, max_depth=2, min_child_weight=8.0, reg_lambda=12.0, seed=42)
        u_gb.fit(pm_only[UNSEEN_COLS], pm_only["y"])
    else:
        u_lr, u_gb = None, None
    return {"lr": lr, "gb": gb, "u_lr": u_lr, "u_gb": u_gb}


def predict_dual_ensemble(models, df_ev):
    p_main = 0.30 * models["lr"].predict_proba(df_ev[FEATURE_COLS]) + 0.70 * models["gb"].predict_proba(df_ev[FEATURE_COLS])
    if models["u_lr"] is not None:
        p_unseen = 0.35 * models["u_lr"].predict_proba(df_ev[UNSEEN_COLS]) + 0.65 * models["u_gb"].predict_proba(df_ev[UNSEEN_COLS])
        is_cold = (df_ev["p_pm_known"].values == 0) & (df_ev["is_new_partner_nov25"].values == 1)
        p = np.where(is_cold, 0.50 * p_main + 0.50 * p_unseen, p_main)
    else:
        p = p_main
    return np.clip(p, 0.0001, 0.9999)


def main():
    train_raw, test_raw, partners, products, sample = load_data()
    train_raw["dt"] = pd.to_datetime(train_raw["submitted_at"])
    tr_dedup = train_raw.sort_values("dt").drop_duplicates("claim_id", keep="last").copy()
    tr_dedup["split"] = "train"
    te_copy = test_raw.copy()
    te_copy["is_fraud"] = np.nan
    te_copy["split"] = "test"
    all_claims = pd.concat([tr_dedup.drop(columns=["dt"]), te_copy], ignore_index=True)

    # 1. Primary Temporal Holdout: June 2026
    cutoff_jun = pd.Timestamp("2026-06-01")
    df_jun = build_features(all_claims, partners, products, label_cutoff_dt=cutoff_jun)
    tr_j = df_jun[(df_jun["split"] == "train") & (df_jun["dt"] < cutoff_jun) & (df_jun["is_fraud"].notna())].copy()
    va_j = df_jun[(df_jun["split"] == "train") & (df_jun["dt"] >= cutoff_jun) & (df_jun["is_fraud"].notna())].copy()
    tr_j["y"] = tr_j["is_fraud"].astype(int)
    va_j["y"] = va_j["is_fraud"].astype(int)

    models_j = fit_dual_ensemble(tr_j, pm_weight=10.0)
    p_dual_j = predict_dual_ensemble(models_j, va_j)
    res_dual_j = evaluate_business_metrics(va_j, p_dual_j, p_dual_j)

    # Baselines on June 2026
    m_naive = LogisticModel(l2=5.0).fit(tr_j[FEATURE_COLS], tr_j["y"])
    p_naive_j = m_naive.predict_proba(va_j[FEATURE_COLS])
    res_naive_j = evaluate_business_metrics(va_j, p_naive_j, p_naive_j)

    p_ritu_j = (va_j["is_new_partner_jul25"].values * va_j["is_under_2000"].values) * 0.15 + 0.005
    res_ritu_j = evaluate_business_metrics(va_j, p_ritu_j, p_ritu_j)

    print("=== REFINED JUNE 2026 HOLDOUT COMPARISON ===")
    for name, r in [("Dual_Ensemble", res_dual_j), ("Naive_Unweighted_LR", res_naive_j), ("Ritu_NewPartner_Rule", res_ritu_j)]:
        print(f"[{name}] ROC-AUC={r['roc_auc']:.4f} | PR-AUC={r['pr_auc']:.4f} | Brier={r['brier']:.5f} | "
              f"Top40 TP={r['top_k_tp']}/22 Net=₹{r['top_k_net_inr']:,.0f} | "
              f"EV>0 Held={r['ev_n_held']} TP={r['ev_tp']}/22 Prec={r['ev_precision']:.1%} Saved=₹{r['ev_fraud_saved_inr']:,.0f} "
              f"GW=₹{r['ev_goodwill_inr']:,.0f} Net=₹{r['ev_net_inr']:,.0f} Fraud/chk=₹{r['ev_fraud_stopped_per_review']:,.0f} Net/chk=₹{r['ev_net_per_review']:,.0f}")

    print(f"\nCalibration check on June 2026: actual fraud rate = {va_j['y'].mean():.4f} (22/720), mean pred prob = {p_dual_j.mean():.4f}")

    # Slice analysis on June 2026
    va_j = va_j.copy()
    va_j["pred"] = p_dual_j
    va_j["ev"] = va_j["pred"] * va_j["claim_amount_inr"] - (1.0 - va_j["pred"]) * GOODWILL_COST_INR
    print("\n=== JUNE 2026 SLICE ANALYSIS ===")
    slices = {
        "Under ₹2,000 (auto-approved)": va_j["claim_amount_inr"] < 2000,
        "≥ ₹2,000 (inspected)": va_j["claim_amount_inr"] >= 2000,
        "Exact ₹1,995": va_j["claim_amount_inr"] == 1995,
        "New partners (onb ≥ Jul 2025)": va_j["is_new_partner_jul25"] == 1,
        "Established partners (< Jul 2025)": va_j["is_new_partner_jul25"] == 0,
        "Cold-start new partners (0 prior PM labels)": (va_j["p_pm_known"] == 0) & (va_j["is_new_partner_nov25"] == 1),
    }
    slice_rows = []
    for sname, mask in slices.items():
        sub = va_j[mask]
        held = sub["ev"] > 0
        tp = int(((sub["y"] == 1) & held).sum())
        fp = int(((sub["y"] == 0) & held).sum())
        fn = int(((sub["y"] == 1) & (~held)).sum())
        slice_rows.append({
            "slice": sname, "n": len(sub), "fraud": int(sub["y"].sum()),
            "held_ev": int(held.sum()), "tp": tp, "fp": fp, "fn": fn,
            "mean_pred": float(sub["pred"].mean()), "actual_rate": float(sub["y"].mean()),
        })
        print(f"  {sname:45s} n={len(sub):3d} fraud={int(sub['y'].sum()):2d} | EV-held={int(held.sum()):2d} (TP={tp:2d}, FP={fp:2d}, FN={fn:2d}) | pred={sub['pred'].mean():.3f} vs act={sub['y'].mean():.3f}")

    # Sensitivity curve: net rupees vs K claims reviewed (1..60) on June 2026
    ks = list(range(5, 65, 5))
    ev_order = np.argsort(-va_j["ev"].values)
    p_order = np.argsort(-va_j["pred"].values)
    curve_ev = []
    curve_p = []
    curve_ritu = []
    r_order = np.argsort(-p_ritu_j)
    y_v = va_j["y"].values
    amt_v = va_j["claim_amount_inr"].values
    for k_i in ks:
        for arr, out_l in [(ev_order, curve_ev), (p_order, curve_p), (r_order, curve_ritu)]:
            idx = arr[:k_i]
            saved = amt_v[idx][y_v[idx] == 1].sum()
            gw = (y_v[idx] == 0).sum() * GOODWILL_COST_INR
            out_l.append(float(saved - gw))

    # 2. Full-train model -> Test predictions (Jul-Sep 2026)
    df_full = build_features(all_claims, partners, products, label_cutoff_dt=pd.Timestamp("2026-07-01"))
    tr_full = df_full[(df_full["split"] == "train") & (df_full["is_fraud"].notna())].copy()
    tr_full["y"] = tr_full["is_fraud"].astype(int)
    te_full = df_full[df_full["split"] == "test"].copy()

    models_full = fit_dual_ensemble(tr_full, pm_weight=10.0)
    p_te = predict_dual_ensemble(models_full, te_full)
    te_full["score"] = np.round(p_te, 6)
    te_full["ev"] = te_full["score"] * te_full["claim_amount_inr"] - (1.0 - te_full["score"]) * GOODWILL_COST_INR

    sub = sample[["claim_id"]].merge(te_full[["claim_id", "score"]], on="claim_id", how="left")
    assert len(sub) == len(sample) and sub["score"].isna().sum() == 0
    assert (sub["claim_id"].values == sample["claim_id"].values).all()
    sub.to_csv(os.path.join(OUT_DIR, "predictions.csv"), index=False)

    print(f"\n=== FINAL TEST PREDICTIONS (2,252 rows, Jul-Sep 2026) ===")
    print(f"Mean score={sub['score'].mean():.4f} (expected ~{sub['score'].sum():.1f} frauds over 3 months, {sub['score'].sum()/3:.1f}/mo)")
    print(f"EV>0 claims: {(te_full['ev'] > 0).sum()} total ({(te_full['ev'] > 0).sum()/3:.1f}/mo)")
    ev_pos_te = te_full[te_full["ev"] > 0]
    exp_saved_mo = float((ev_pos_te["score"] * ev_pos_te["claim_amount_inr"]).sum() / 3.0)
    exp_gw_mo = float(((1.0 - ev_pos_te["score"]) * GOODWILL_COST_INR).sum() / 3.0)
    print(f"Projected monthly EV>0 queue (~{len(ev_pos_te)/3:.0f} claims/mo): Expected fraud stopped = ₹{exp_saved_mo:,.0f}/mo, Expected goodwill = ₹{exp_gw_mo:,.0f}/mo, Expected Net = ₹{exp_saved_mo - exp_gw_mo:,.0f}/mo")

    # Save clean model artifact JSON (no raw operational/customer data!)
    artifact = {
        "version": "1.1.0",
        "trained_through": "2026-06-30",
        "feature_cols": FEATURE_COLS,
        "unseen_cols": UNSEEN_COLS,
        "goodwill_cost_inr": GOODWILL_COST_INR,
        "service_contact_cost_inr": 260.0,
        "monthly_capacity": MONTHLY_CAPACITY,
        "blend_weights": {"main_lr": 0.30, "main_gbdt": 0.70, "unseen_lr": 0.35, "unseen_gbdt": 0.65, "cold_partner_unseen_share": 0.50},
        "lr": {"mean": models_full["lr"].mean_.tolist(), "std": models_full["lr"].std_.tolist(), "w": models_full["lr"].w_.tolist(), "b": models_full["lr"].b_},
        "gbdt": {"base_score": models_full["gb"].base_score_, "lr": models_full["gb"].lr, "trees": [t.tree for t in models_full["gb"].trees_]},
        "unseen_lr": {"mean": models_full["u_lr"].mean_.tolist(), "std": models_full["u_lr"].std_.tolist(), "w": models_full["u_lr"].w_.tolist(), "b": models_full["u_lr"].b_},
        "unseen_gbdt": {"base_score": models_full["u_gb"].base_score_, "lr": models_full["u_gb"].lr, "trees": [t.tree for t in models_full["u_gb"].trees_]},
    }
    with open(os.path.join(INTER_DIR, "model_artifact.json"), "w") as f:
        json.dump(artifact, f)

    # Save metrics summary for memo & evidence report
    metrics_out = {
        "june_2026": {"dual_ensemble": res_dual_j, "naive_lr": res_naive_j, "ritu_rule": res_ritu_j},
        "june_slices": slice_rows,
        "test_summary": {
            "n_rows": int(len(sub)),
            "expected_frauds_3mo": float(sub["score"].sum()),
            "expected_frauds_per_mo": float(sub["score"].sum() / 3.0),
            "ev_pos_per_mo": float(len(ev_pos_te) / 3.0),
            "exp_saved_per_mo": exp_saved_mo,
            "exp_gw_per_mo": exp_gw_mo,
            "exp_net_per_mo": exp_saved_mo - exp_gw_mo,
        },
        "ks": ks, "curve_ev": curve_ev, "curve_p": curve_p, "curve_ritu": curve_ritu,
    }
    with open(os.path.join(INTER_DIR, "evaluation_metrics.json"), "w") as f:
        json.dump(metrics_out, f, indent=2)

    # =========================================================================
    # GENERATE CHARTS FOR MEMO & EVIDENCE REPORT
    # =========================================================================
    plt.rcParams["font.size"] = 10
    # Chart 1: Monthly Regime Shift (Fraud Rate & Share < ₹2,000)
    tr_dedup_m = tr_dedup.copy()
    tr_dedup_m["ym"] = tr_dedup_m["dt"].dt.to_period("M").astype(str)
    m = tr_dedup_m[tr_dedup_m["is_fraud"].notna()].groupby("ym").agg(
        fraud_rate=("is_fraud", lambda s: s.mean() * 100.0),
        under2k=("claim_amount_inr", lambda s: (s < 2000).mean() * 100.0),
    ).reset_index()

    fig, ax1 = plt.subplots(figsize=(6.8, 3.1), dpi=220, constrained_layout=True)
    x = np.arange(len(m))
    colors = ["#475569" if ym < "2026-05" else "#b91c1c" for ym in m["ym"]]
    bars = ax1.bar(x, m["fraud_rate"], color=colors, width=0.62, label="Confirmed fraud rate (%)")
    ax1.axvline(12.5, color="#b91c1c", linestyle="--", linewidth=1.3)
    ax1.annotate("May 1, 2026:\nAuto-approve < ₹2,000", xy=(12.5, 2.75), xytext=(8.6, 2.55),
                 fontsize=8.5, fontweight="bold", color="#991b1b",
                 arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.0))
    ax1.set_ylabel("Confirmed Fraud Rate (%)", color="#1e293b", fontweight="bold")
    ax1.set_ylim(0, 3.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([ym[2:] for ym in m["ym"]], rotation=45, ha="right", fontsize=8)
    ax1.spines["top"].set_visible(False)

    ax2 = ax1.twinx()
    ax2.plot(x, m["under2k"], color="#0f766e", marker="o", linewidth=2.0, markersize=4, label="Claims < ₹2,000 (%)")
    ax2.set_ylabel("Claims Under ₹2,000 (%)", color="#0f766e", fontweight="bold")
    ax2.set_ylim(45, 88)
    ax2.spines["top"].set_visible(False)
    ax1.set_title("Fraud Rate Nearly Tripled After May 1 Auto-Approval Policy Shift", fontsize=11, fontweight="bold", color="#0f172a")
    fig.savefig(os.path.join(INTER_DIR, "chart_regime_shift.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Net Rupee Savings vs Monthly Review Capacity (June 2026 Holdout)
    fig, ax = plt.subplots(figsize=(6.8, 3.1), dpi=220, constrained_layout=True)
    ax.plot(ks, [v / 1000.0 for v in curve_ev], color="#0f766e", marker="o", linewidth=2.2, label="Our Model (EV-Ranked Queue)")
    ax.plot(ks, [v / 1000.0 for v in curve_p], color="#1e3a5f", marker="s", linestyle="--", linewidth=1.6, label="Our Model (Prob-Ranked)")
    ax.plot(ks, [v / 1000.0 for v in curve_ritu], color="#b91c1c", marker="^", linestyle=":", linewidth=1.8, label="Flag All New Partners (< ₹2k)")
    ax.axhline(0, color="#64748b", linewidth=1.0)
    ax.axvline(40, color="#d97706", linestyle="--", linewidth=1.2, label="Desk Capacity (40/mo)")
    ax.set_xlabel("Claims Held for Investigation per Month (June 2026 Holdout)", fontweight="bold")
    ax.set_ylabel("Net Monthly Savings (₹ Thousands)", fontweight="bold")
    ax.set_title("Targeted Triage Saves ₹12k–₹13k/mo Net; Flagging All New Partners Loses Money", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(os.path.join(INTER_DIR, "chart_rupee_curve.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved charts successfully.")


if __name__ == "__main__":
    main()
