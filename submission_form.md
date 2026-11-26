# Kestrel Home — Warranty Claim Review (Variant C) — Submission Form Answers

---

### 1. What did you build, and what business outcome does it move? State the number and the money.
I built a pre-payout warranty fraud triage system (FastAPI JSON API + single-screen Investigation Desk UI + pure-NumPy dual-ensemble model) that ranks incoming claims by **calibrated fraud probability** and **expected net rupee value** (`EV = P(fraud) × claim_amount − (1 − P(fraud)) × ₹380 goodwill`) under the investigation desk's **40-claim/month** capacity cap, outputting plain-English reasons for Kestrel reviewers.

- **Business outcome moved:** Net rupees recovered per month after ₹380 customer goodwill costs, without penalizing clean Tier-2/3 partners.
- **The number & the money (June 2026 out-of-time holdout — 720 claims, 22 frauds, ₹45,673 total fraud):**
  - **Smart EV > 0 Queue (25 claims held/month):** Catches **11/22 frauds (44.0% precision)**, stops **₹16,585** in fraud at **₹5,320** goodwill cost = **+₹11,265/month net** (**₹663 fraud stopped per claim checked**, **₹451 net per claim checked**), leaving 15 desk slots free.
  - **Full 40-claim Desk Cap:** Catches **16/22 frauds (72.7% recall)**, stops **₹21,879** at **₹9,120** goodwill = **+₹12,759/month net**.
  - **Comparison:** Doing nothing gets 96.9% accuracy and **₹0**; flagging all new partners' sub-₹2,000 claims yields **-₹245/month net loss**.
  - **Q3 (Jul–Sep 2026) projection:** ~**₹32,391/month** fraud stopped, **~₹23,562/month net** after goodwill.

---

### 2. Expected score on `predictions.csv` and why
- **Expected test score:** **ROC-AUC 0.88–0.93** and **PR-AUC 0.45–0.58** (expected ~85 fraudulent claims across the 2,252 Jul–Sep rows, ~3.8% rate).
- **Why:** On the June 2026 out-of-time holdout, the dual ensemble achieved **0.9356 ROC-AUC**, **0.5272 PR-AUC**, and **0.0200 Brier score**; on 5-fold unseen-partner Group CV across May–June, the behavioral branch achieved **0.9356 ROC-AUC** and **0.6091 PR-AUC**. Because Jul–Sep introduces 14 brand-new partners with zero historical labels and potential fraudster adaptation, I expect a modest 0.01–0.05 ROC-AUC drop relative to June, cushioned by the cold-partner behavioral velocity branch.

---

### 3. What does one prediction cost, and what would a month cost at Kestrel's volume (about 750 warranty claims a month)? Show the arithmetic.
- **Paid API calls used:** **None (₹0.00 / $0.00).** Inference runs locally in pure NumPy from a 120 KB JSON model artifact in ~2 ms per claim on a single CPU core.
- **At Kestrel's volume (~750 claims/month):**
  - Per-prediction API/model cost: **₹0.00**
  - Monthly API/model cost: `750 × ₹0.00 = ₹0.00/month`
  - Hosting cost: Runs comfortably on an existing CRM/operations server (₹0 incremental) or a minimal cloud container (~₹500–₹800/month ≈ ₹0.67–₹1.07 per claim).
- *(Note: If evaluated against the template's Vireo volume of ~650 tickets/week ≈ 2,817 tickets/month: `2,817 × ₹0.00 = ₹0.00/month` in API calls, ~₹0.20–₹0.30/ticket on a small ₹500–₹800/month container.)*

---

### 4. How do you know it works? Sample size, how you checked, error rate, and the kind of case it gets wrong.
- **Sample size & hygiene:** 12,029 raw rows → **11,348 unique claims** after deduplicating 681 partner resubmissions (0 label conflicts); 202 open CRM claims with blank `is_fraud` excluded from training labels; 4,606 `legacy_zoho` rows downweighted 0.5× because undecided cases were migrated as `0`.
- **How I checked (zero random splits, zero leakage):**
  1. **Primary temporal holdout (June 2026, `n = 720`, 22 frauds):** Trained strictly on claims ≤ May 31, 2026, with causal partner history. **ROC-AUC 0.9356, PR-AUC 0.5272, Brier 0.0200**; EV>0 queue false-positive rate **56.0%** among held claims (14 FPs / 25 held) and **1.9%** overall (14 / 698 genuine claims); false-negative rate **50.0%** at EV>0 (11/22 missed) and **27.3%** at Top-40 (6/22 missed).
  2. **Unseen-partner 5-fold Group CV (May–Jun 2026, `n = 1,431`, 36 frauds):** Zeroed out partner label history; **ROC-AUC 0.9356, PR-AUC 0.6091**, Top-80 caught 31/36 frauds (86.1% recall).
  3. **Pre-May temporal holdout (Mar–Apr 2026, `n = 1,441`, 18 frauds):** **ROC-AUC 0.7642, PR-AUC 0.4650**, EV>0 Net **₹54,725**.
- **Cases it gets wrong:**
  1. **Cold-start first 1–2 claims of brand-new fraud outlets** (4/11 FNs in June: `SP3118` and `SP3286` onboarded June 3–4 before velocity spiked).
  2. **Genuine sub-₹2,000 claims from compromised outlets** (9 FPs in June: ~36% of sub-₹2,000 claims from the 7 bad outlets are genuine and indistinguishable without invoice/photo checks).
  3. **Isolated high-value outliers from previously clean older partners** (1 FN in June: `WC711262`, ₹17,866 from `SP3275`).

---

### 5. Did you change, narrow, or push back on the client's ask? What, when, and why.
Yes — three explicit pushbacks grounded in the data and Operations Policy v4.1:
1. **Pushed back on the 97% accuracy KPI:** With 2.5%–3.1% fraud, an all-zero model hits 97%–98.8% accuracy while stopping ₹0. Reframed the deliverable around Farhan's metric: **net rupees saved per claim checked** under the 40-claim/month cap.
2. **Pushed back on Ritu's "newer partners are the problem" framing:** 52 of 60 partners onboarded since July 2025 have **zero** fraud. Blanket-flagging new partners loses **₹245/month net** and harms Tier-2/3 cities. Narrowed action to **7 specific outlets** (92% of May–June fraud) plus behavioral velocity monitoring for newly onboarded outlets.
3. **Pushed back on raw data in a public repository (Policy §10):** Operations Policy §10 prohibits uploading operational/customer data to public repos. Kept `predictions.csv` at repo root as requested, git-ignored all raw CSVs, and shipped only a JSON model artifact with zero customer/claim records.

---

### 6. What is wrong with what you are handing us? Be specific: bugs, shortcuts, things you know are off.
1. **Cold-start delay on brand-new partners:** A dishonest partner onboarded this week won't trigger the EV>0 threshold on claim #1 or #2 until their 60-day velocity crosses ~3+ sub-₹2,000 claims/30 days (missed 4/4 June claims from `SP3118` and `SP3286` during their onboarding month).
2. **Only 2 months of post-May labels (36 frauds):** Regime weights (10× post-May) and the unseen-partner branch are calibrated on May–June 2026 alone; probabilities could drift if fraudsters abandon ₹1,995 structuring once Kestrel changes policy.
3. **Stateless API requires caller-supplied partner aggregates:** Because Policy §10 bars bundling raw operational tables in a public repo, `POST /predict` expects the CRM caller to pass rolling 60-day partner counts (defaulting to neutral priors if omitted). In production, this must read from a live CRM/feature store.
4. **Legacy Zoho label noise shortcut:** Downweighting `legacy_zoho` by 0.5× is a pragmatic heuristic rather than formal positive-unlabeled (PU) learning, and the 202 open CRM cases are dropped rather than semi-supervised.
5. **No automated retraining/feedback loop yet:** As investigators close the 40 monthly reviews, outcomes need a weekly batch job to refresh partner counters and recalibrate probabilities.

---

### 7. What did you deliberately leave out, and why that rather than something else?
- **LLM/embedding scoring of `claim_description` and `inspector_note`:** Descriptions are 12 repetitive templated phrases with near-uniform fraud rates, and `inspector_note` is blank for 97% of post-May fraud (auto-approved < ₹2,000). Worse, 4 rows contain prompt-injection strings targeting automated LLM reviewers. Leaving out an LLM eliminated API cost, latency, and prompt-injection surface with zero accuracy loss.
- **Heavyweight ML binaries (`lightgbm`, `xgboost`, `scikit-learn`):** Writing a clean pure-NumPy/SciPy GBDT + Logistic Regression pipeline kept runtime dependencies to 4 lightweight packages (`fastapi`, `uvicorn`, `numpy`, `pydantic`) so the service boots reliably on any clean machine.
- **Raw data files in git:** Excluded per Operations Policy §10.

---

### 8. Anything you built or found that nobody asked for?
1. **Exact ₹1,995 structuring discovery:** ₹1,995 appeared **0 times** pre-May, **87 times** in May–June (8 frauds, 9.2% rate), and **129 times** in Jul–Sep test—direct evidence of threshold gaming ₹5 below the ₹2,000 inspection cutoff.
2. **Dynamic EV > 0 break-even triage (`p > 380 / (amount + 380)`):** Instead of blindly filling all 40 monthly review slots (which wastes ₹380 goodwill on low-value claims), holding only positive-EV claims cuts desk load to 25/month while raising net return per review to ₹451.
3. **Early-warning Q3 watchlist of 6 brand-new partners:** Identified `SP3252`, `SP3307`, `SP3287`, `SP3357`, `SP3229`, and `SP3300` (onboarded late June–August 2026, 0 train rows) already exhibiting 3–4× normal sub-₹2,000 velocity and ₹1,995 structuring in `test_unlabelled.csv`.
4. **Prompt-injection audit:** Detected and neutralized 4 adversarial prompt-injection payloads hidden in `claim_description`.

---

### 9. What did you use AI for? Which tools and models, where they helped, where they wasted your time, what you threw away. Link your three-minute screen recording here.
- **Tools & models used:** Gemini (task/coding assistant) for exploratory data analysis scripts, pure-NumPy GBDT/Logistic Regression implementation, FastAPI + HTML/JS scaffolding, automated tests, and executive memo formatting.
- **Where AI helped:** Rapidly surfacing the May 1 regime shift, the ₹1,995 structuring spike, the 7-outlet concentration inside the 60 new partners, and the 4 prompt-injection rows; building a zero-dependency NumPy inference engine and test suite quickly.
- **Where it wasted time / what was discarded:** Discarded an initial unweighted single-model Logistic Regression (PR-AUC 0.3476, missed the post-May regime shift), discarded serial-number reuse as a primary feature after EDA showed serials come from a shared ~7,800-ID pool with no fraud lift, and discarded complex multi-file frontend tooling in favor of a single self-contained `index.html`.
- **Three-minute screen recording link:** `[Paste your 3-minute screen recording URL here]`

---

### 10. Someone picks this up on Monday and you are unreachable. The three things they need to know.
1. **Do not retrain unweighted across all 15 months:** Pre-May 2026 (high-value franchise fraud) and post-May 2026 (sub-₹2,000 uninspected structuring) are two different regimes. Keep post-May upweighting (or train post-May-only once ≥4 months of post-May labels accumulate) and keep `legacy_zoho` downweighted because its undecided cases were migrated as `0`.
2. **Wire the live CRM rolling 60-day partner counters into `POST /predict`:** The service is intentionally stateless (no raw data bundled per Policy §10). Populate `partner_postmay_frauds`, `partner_postmay_known`, `partner_60d_claims`, `partner_60d_under2k_claims`, and `partner_60d_1995_claims` from the CRM before calling `/predict`, and refresh weekly as investigators close cases.
3. **Watch for policy-adaptation drift once ₹1,995 is closed:** If Ops adds spot-checks on ₹1,850–₹1,999 claims next week, fraudsters will shift to ₹1,500–₹1,849 or rotate to newly onboarded outlets—monitor the `Cold-start new partners` slice weekly.

---

### 11. Submission Links & Hours
- **Honest hours spent:** `[Enter your total hours, e.g. 6.5]`
- **Public Google Drive Link:** `[Paste your Public Google Drive Link]`
- **GitHub Repo Link (Public):** `[Paste your Public GitHub Repo URL]`
