# Causal AI Uplift Engine: Precision Marketing & ROI Optimization

An end-to-end Causal Machine Learning and Heterogeneous Treatment Effect (HTE) pipeline designed to optimize CRM marketing interventions. Traditional machine learning models predict purchase propensity ($P(Y=1 \mid X)$), leading to wasted budget on users who would buy organically. This engine isolates the Conditional Average Treatment Effect (CATE) to target true incremental conversions while protecting against negative treatment effects.

---

## 📌 Executive Summary & Financial Impact

Evaluating on a held-out test set ($N = 12,800$) from the Kevin Hillstrom E-Commerce benchmark, this pipeline isolates the **6.6% "Persuadable" customer segment** and eliminates contact waste across non-responsive cohorts.

* **+1,206.1% ROI Improvement** over traditional blanket email campaigns.
* **93.4% Cost Reduction** in marketing spend ($1,920.00 reduced to $126.75 on test set).
* **Positive Incremental Profitability:** Shifted campaign profit from **-$955.30** (net loss due to contact cannibalization) to **+$37.37** (net gain).
* **Zero-Signal Robustness:** Passed placebo treatment refutation tests (Qini score dropped to **-1.1657** on randomized treatment noise vs. **32.0737** on champion signal).

---

## 💰 Financial Backtest Simulation

*Assumptions: $15.00 Net Margin per conversion, $0.15 Cost per email contact.*

| Targeting Strategy | Contacted Users | Total Cost ($) | Incremental Profit ($) | Campaign ROI (%) |
| :--- | :---: | :---: | :---: | :---: |
| **1. Blanket Campaign (Contact All)** | 12,800 | $1,920.00 | -$955.30 | 6.6% |
| **2. Random Selection (20% Budget)** | 2,560 | $384.00 | -$191.06 | 6.6% |
| **3. Causal Uplift (Persuadables Only)** | **845** | **$126.75** | **+$37.37** | **85.8%** |

---

## 🎯 The 4 Causal Marketing Quadrants

The customer base is categorized into four actionable segments using predicted uplift ($\hat{\tau}_i$) and baseline non-intervention probabilities:

| Quadrant | Test Distribution | User Behavior | Causal Decision Rule |
| :--- | :---: | :--- | :--- |
| **1. Persuadables** | **6.6% (845)** | Converts *only* when contacted | **Target Exclusively** (Maximizes ROI) |
| **2. Sure Things** | **38.5% (4,925)** | Converts organically regardless of contact | **Suppress** (Zero incremental value) |
| **3. Lost Causes** | **47.6% (6,090)** | Never converts regardless of contact | **Suppress** (Wasted ad spend) |
| **4. Sleeping Dogs** | **7.3% (940)** | Contact causes churn/unsubscribes ($\hat{\tau} < 0$) | **Suppress** (Protects customer base) |

---

## 🔬 Causal Meta-Learner Benchmark

Eight candidate meta-learner architectures were evaluated on held-out test data using the **Area Under the Qini Curve (Qini AUC)** to quantify cumulative incremental gains:

**Core Objective — Conditional Average Treatment Effect (CATE):**  
$$\tau(X) = \mathbb{E}[Y \mid X, T=1] - \mathbb{E}[Y \mid X, T=0]$$
> **In plain terms:** We predict how much *higher* a customer's chance of buying becomes specifically because we emailed them, subtracting out what they would have bought anyway.

| Model Architecture | Methodology | Qini AUC Score | Rank / Status |
| :--- | :--- | :---: | :---: |
| **S-Learner (Champion)** | Single-model unified estimator with treatment interaction terms | **32.0737** | 🥇 Champion |
| **X-Learner** | Crossover counterfactual imputation with propensity weighting | **31.8666** | 🥈 Runner-Up |
| **R-Learner** | Residualized Robinson loss with cross-fitting | **29.1322** | 🥉 |
| **LightGBM CATE** | Fast gradient boosted regression on transformed outcomes | **28.7621** | 4th |
| **Transformed Outcome** | Athey-Imbens modified outcome re-weighting | **28.2798** | 5th |
| **DR-Learner** | Doubly robust multi-stage orthogonal estimation | **28.2246** | 6th |
| **T-Learner** | Two independent sub-models for treatment & control cohorts | **27.9299** | 7th |
| **Baseline Propensity** | Standard supervised prediction ($P(Y \mid X)$) | **18.3566** | Non-Causal Baseline |

---

## 🎯 Multi-Treatment Causal Policy Optimization

The engine extends binary uplift into multi-arm campaign optimization. Instead of a single intervention flag, it estimates counterfactual treatment effects across distinct marketing creatives against the holdout baseline:

$$\tau_{\text{mens}}(X) = \mathbb{E}[Y \mid X, T = \text{Mens}] - \mathbb{E}[Y \mid X, T = \text{Holdout}]$$

$$\tau_{\text{womens}}(X) = \mathbb{E}[Y \mid X, T = \text{Womens}] - \mathbb{E}[Y \mid X, T = \text{Holdout}]$$

### Optimal Policy Distribution ($N = 64,000$)

| Policy Decision | Targeted Users | Population Share | Strategic Action |
| :--- | :---: | :---: | :--- |
| **Holdout (No E-Mail)** | 55,382 | **86.53%** | Suppress contact (Negative/zero incremental uplift) |
| **Send Mens E-Mail** | 7,161 | **11.19%** | Route dynamically to Men's product creative |
| **Send Womens E-Mail** | 1,457 | **2.28%** | Route dynamically to Women's product creative |

*Output artifact: `data/processed/multi_treatment_policy.csv` contains individualized per-customer uplift scores and routing flags.*

## 🛡️ Robustness Validation: Placebo Refutation Test

To confirm that model predictions reflect genuine causal signal rather than spurious correlation, a placebo refutation test was conducted by replacing treatment assignments with random Bernoulli noise ($\alpha = 0.5$):


============================================================
🛡️ CAUSAL ROBUSTNESS: PLACEBO REFUTATION TEST
============================================================
Original Champion Qini Score: ~32.0737
Placebo Qini Score (Noise):    -1.1657

Conclusion:
✅ PASSED: The model rejects randomized noise, confirming true causal signal.

---

## 📊 Visual Diagnostics & Explainability

### 1. Cumulative Qini Gain Curves
The Qini curve quantifies cumulative incremental conversions gained as a function of the targeted customer population. The S-Learner and X-Learner meta-learners significantly outperform both random allocation and non-causal propensity baselines.

![Qini Curve Comparison](reports/figures/qini_curve_comparison.png)

### 2. Heterogeneous Feature Attribution (SHAP)
Using TreeExplainer on the causal estimator, SHAP values isolate which customer attributes drive sensitivity to marketing interventions. Historical spend amounts, recency, and past multi-channel purchase behavior emerge as the strongest moderators of treatment effect.

![SHAP Feature Importance](reports/figures/shap_summary_plot.png)

### 3. Positivity & Propensity Overlap
Validates the unconfoundedness and positivity assumptions by verifying that treatment and control groups share common support across the estimated propensity distribution.

![Propensity Overlap](reports/figures/propensity_overlap.png)