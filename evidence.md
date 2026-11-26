# Evidence That It Works — And How Often It Does Not

## 1. Why Naive Evaluation Lies on This Dataset
Four structural realities in Kestrel's data invalidate standard random train/test splits and overall accuracy:
1. **Extreme class imbalance (1.26% overall, 2.52% post-May):** A trivial model predicting "not fraud" for every claim achieves **98.7% overall accuracy** (96.9% in June 2026) while stopping **₹0**.
2. **May 1, 2026 policy regime shift:** Auto-approving claims under ₹2,000 without inspection caused sub-₹2,000 claim share to jump from **60.8% → 76.2%** (77.0% in Jul–Sep test), inspected share to drop from **92.9% → 22.4%**, and fraud rate to nearly triple (**1.08% → 1.97% in May → 3.06% in June**). Pre-May fraud averaged ₹5,433 (older franchises, high claim/MRP ratios); post-May fraud averages ₹1,865 (35/36 claims under ₹2,000, with 8 claims structured at exactly **₹1,995**).
3. **Duplicate resubmissions & legacy label corruption:** `train.csv` contains **681 duplicate `claim_id`s** (12,029 rows → 11,348 unique claims; 0 label conflicts). In `crm`, **202 open cases** have blank `is_fraud` (excluded from training labels). In `legacy_zoho` (pre-Oct 2025, 4,606 unique claims), undecided cases were migrated as `0` (~3% false-negative label noise), so we downweight `legacy_zoho` rows by 0.5×.
4. **Prompt-injection text in `claim_description`:** Four rows contain adversarial instructions embedded inside fault descriptions. Our pipeline ignores free-text instructions completely and uses structured, leak-free tabular features.

## 2. Validation Protocol (Strictly Out-of-Time + Unseen-Partner)
All partner label-history features are computed **causally** (using only confirmed outcomes strictly prior to both the claim timestamp and the validation cutoff). We evaluated on three distinct splits:
- **Primary Holdout (June 2026, `n = 720`, 22 frauds, ₹45,673 fraud):** Trained strictly on claims ≤ May 31, 2026. Mirrors deployment under the post-May regime.
- **Unseen-Partner Generalization (5-Fold GroupKFold by `partner_id` on May–Jun 2026, `n = 1,431`, 36 frauds):** Zeroes out all partner label-history features to test how well behavioral velocity and structuring signals catch **brand-new partners** (critical because Jul–Sep test contains 14 partners never seen in `train.csv`).
- **Pre-May Temporal Holdout (Mar–Apr 2026, `n = 1,441`, 18 frauds):** Verifies legacy high-value fraud detection.

## 3. Quantitative Results (June 2026 Primary Holdout)

| Model / Rule | ROC-AUC | PR-AUC | Brier | Top-40 TP (Recall) | Top-40 Net ₹ | EV>0 Held | EV>0 TP (Prec) | Fraud Stopped / Check | Net ₹ / Check | EV>0 Net ₹/mo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy All-Zero (96.9% Acc) | 0.5000 | 0.0306 | 0.0306 | 0/22 (0%) | ₹0 | 0 | 0 (—) | ₹0 | ₹0 | ₹0 |
| Flag All New Partners (< ₹2k) | 0.9073 | 0.2766 | 0.0248 | 9/22 (40.9%) | **-₹245** | 0 | 0 (—) | ₹0 | ₹0 | ₹0 |
| Naive Unweighted LR | 0.8777 | 0.3476 | 0.0271 | 13/22 (59.1%) | ₹7,298 | 30 | 10 (33.3%) | ₹490 | ₹236 | ₹7,092 |
| **Dual Ensemble (Deployed)** | **0.9356** | **0.5272** | **0.0200** | **16/22 (72.7%)** | **₹12,759** | **25** | **11 (44.0%)** | **₹663** | **₹451** | **₹11,265** |

- **Unseen-Partner 5-Fold Group CV (May–Jun 2026):** ROC-AUC **0.9356**, PR-AUC **0.6091**, Top-80 (2 months) catches **31/36 frauds (86.1% recall)** for **₹26,997 net** (₹13,499/mo).
- **Pre-May Holdout (Mar–Apr 2026):** ROC-AUC **0.7642**, PR-AUC **0.4650**, EV>0 Net **₹54,725** (higher per-claim value pre-May).
- **Calibration on June 2026:** Actual fraud rate **3.06%** (22/720) vs mean predicted probability **2.36%** (Brier **0.0200**).

## 4. Slice Performance & Where the Model Fails (June 2026)

| Slice | Claims | Actual Frauds | EV>0 Held | TP | FP | FN | Mean Pred | Actual Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Under ₹2,000 (auto-approved) | 553 | 21 | 20 | 11 | 9 | 10 | 2.7% | 3.8% |
| ≥ ₹2,000 (inspected) | 167 | 1 | 5 | 0 | 5 | 1 | 1.1% | 0.6% |
| Exact ₹1,995 structuring | 47 | 3 | 6 | 3 | 3 | 0 | 9.7% | 6.4% |
| New partners (onb ≥ Jul 2025) | 106 | 20 | 20 | 11 | 9 | 9 | 12.8% | 18.9% |
| Established partners (< Jul 2025) | 614 | 2 | 5 | 0 | 5 | 2 | 0.6% | 0.3% |
| **Cold-start new partners (0 PM labels)** | **19** | **4** | **0** | **0** | **0** | **4** | **2.3%** | **21.1%** |

### Specific Failure Modes (How Often It Gets Cases Wrong)
1. **Cold-start blind spot on a brand-new partner's first 1–2 claims (4 of 11 FNs in June):** `SP3118` and `SP3286` onboarded on June 3–4, 2026 and submitted 2 fraudulent claims each in June. With zero prior labels and only 1–2 claims on file, their velocity hadn't spiked yet, so the EV>0 threshold missed all 4. Once they scaled to 4–7 claims/month (as in Jul–Sep), the behavioral branch flags them immediately.
2. **False positives on clean claims from flagged outlets (9 FPs in June):** Inside the 7 active fraud outlets, ~36% of sub-₹2,000 claims are still genuine. Without invoice or photo verification, the model cannot separate a genuine ₹1,200 repair from a fake ₹1,200 claim submitted by the same dishonest outlet—each FP costs ₹380 in goodwill.
3. **One-off high-value outliers from previously clean older partners (1 FN, 5 FPs on ≥ ₹2,000):** `WC711262` (₹17,866 from `SP3275`, onboarded 2022, 0 prior frauds) was missed; meanwhile, 5 legitimate high-value claims from older partners were held as FPs.
4. **Small post-May sample size:** Only 2 months (36 confirmed frauds) exist under the post-May regime; weekly recalibration is required as July–September outcomes close.

## 5. Expected Score on `test_unlabelled.csv` (Jul–Sep 2026)
- **Expected ROC-AUC:** **0.88 – 0.93**
- **Expected PR-AUC:** **0.45 – 0.58**
- **Why:** June holdout achieved 0.9356 ROC-AUC and 0.5272 PR-AUC, and our 5-fold unseen-partner behavioral CV achieved 0.9356 ROC-AUC and 0.6091 PR-AUC. Because Jul–Sep introduces 14 brand-new partners with zero historical labels (and potential adaptation by existing fraudsters), we expect slight degradation of 0.01–0.05 ROC-AUC relative to June, mitigated by our dual-path behavioral velocity branch.
