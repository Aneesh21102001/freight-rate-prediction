# 2–3 Minute Loom Walkthrough Script

**Target Duration:** ~2 minutes 40 seconds (~400 spoken words at a calm, confident pace).  
**Suggested Tabs Open Before Recording:**
1. `reports/figures/fig1_quote_signal_trap.png` & `fig3_temporal_quarter_end.png` (or `reports/Freight_Rate_ML_Report.docx`)
2. `scorer_results/candidate_december.png`
3. `src/features.py` and `src/models.py` in your editor
4. Terminal showing `score.py` passing cleanly

---

## [0:00 – 0:30] Intro & Key EDA Findings *(Show Fig 3 & Fig 4)*
> "Hi Spotter team — I'm going to walk through my freight rate prediction solution in about two and a half minutes.
>
> Starting with data exploration: `train_test.csv` covers 48,000 loads from January to October 2025 across 64 cities, while `validation.csv` shifts into the future — November and December 2025 — and introduces **8 completely unseen cities** affecting **12.1%** of validation loads.
>
> Looking closely at rates over time, three temporal drivers stood out: a strong weekly and seasonal wave tracked by `market_index`, a steady **~7% annualized upward trend**, and a sharp **quarter-end linear ramp** across March, June, and September — strongest for Flatbed (+8%), Reefer (+5%), and Dry Van (+2.5%) — which directly governs December as Q4-end. Spatially, city rate effects follow a smooth geographic gradient (`R² ≈ 0.91` out-of-city) plus smaller lane-specific premia."

---

## [0:30 – 1:10] Data-Quality Issues & How I Addressed Them *(Show Fig 1 & Fig 2)*
> "I found four major data-quality issues — including one classic leakage trap:
>
> 1. **`quote_signal` trap:** In 9 of 10 training months, `quote_signal` leaks `rate/mile` with `r ≈ ±0.99`, flipping sign between months — but it collapses to pure noise in August (`r = -0.02`) and in Nov–Dec validation. Dropping it prevents catastrophic generalization failure.
> 2. **Corrupted target labels:** **1.41% (677 rows)** of training rates are multiplicatively corrupted (`0.18x–0.43x` or `2.2x–5.1x`). Inside each training fold, I filter them with a robust L1 LightGBM residual threshold (`|log_resid| < 0.35`), where inliers and outliers are cleanly separated.
> 3. **Negative & missing weights:** 292 train and 145 validation weights are negative. Residual checks proved these are pure sign-flips, so I recover them via `abs(weight)` and impute missing values with the training median.
> 4. **Missing `market_index`:** Imputed using the same-day cross-load mean, which also denoises per-load jitter while preserving observed load-level deviations."

---

## [1:10 – 1:45] Training & Validation Strategy *(Show Fig 5 / CV Table)*
> "Because `validation.csv` tests both **future time** and **unseen cities**, a random split would severely overestimate accuracy — especially if `quote_signal` were kept.
>
> Instead, I built a **3-fold expanding-window spatio-temporal CV** (`May–Jun`, `Aug–Sep`, `Sep–Oct`), where each fold holds out a future 2-month block containing a quarter-end month **and** 8 unseen cold-start cities. All outlier filtering, imputers, and encoders are fit strictly inside each training fold.
>
> On this benchmark, a naive LightGBM with `quote_signal` gets **$277 RMSE (7.47% MAPE)**. Cleaning the data brings pure LightGBM down to **$80.78 RMSE (2.39% MAPE)**, and my final hybrid architecture cuts error nearly in half again to **$44.45 RMSE, $30.35 MAE, 1.27% MAPE, and 0.9990 R²** — with **1.43% MAPE** even on unseen cities."

---

## [1:45 – 2:15] Model Reasoning & December Chart *(Show `candidate_december.png`)*
> "Why a **Hybrid Spatial-Temporal GAM + Residual GBDT Ensemble** instead of pure trees?
>
> Pure GBDTs cannot extrapolate a linear time trend past October 31 and degrade on unseen city IDs. So **Stage 1** fits a regularized hierarchical GAM in `log(rate)` space with cubic B-splines for distance and weight, explicit linear trend + 1st annual harmonic, equipment-specific quarter-end ramps, a multi-scale 2D RBF spatial surface for cold-start cities, and Empirical-Bayes shrunk corridor/lane effects. **Stage 2** trains regularized LightGBM and XGBoost on 5-fold out-of-fold Stage-1 residuals using continuous spatial and load features — explicitly excluding raw `day_of_year` and city IDs so trees never break extrapolation.
>
> You can see the payoff on `candidate_december.png`: smooth weekly oscillation combined with a steady Q4-end ramp from **$842 on Dec 1 to $888 on Dec 31**."

---

## [2:15 – 2:45] Code Walkthrough & Verification *(Scroll `src/features.py`, `src/models.py`, `src/train_predict.py`)*
> "Briefly walking through the code:
> - `src/features.py` handles leakage removal, `abs(weight)` recovery, daily `market_index` denoising/imputation, spatial geometry, quarter-end ramp features, and the in-fold L1 outlier filter (`detect_inliers_l1`).
> - `src/models.py` defines `SpatialTemporalGAM` (Cholesky Ridge + hierarchical Empirical-Bayes lane shrinkage) and `HybridFreightRateModel` (Stage-1 OOF residual boosting with LightGBM + XGBoost).
> - `src/validation.py` runs the 3-fold spatio-temporal benchmark, and `src/train_predict.py` executes the full pipeline end-to-end.
> - Finally, `score.py` verified all 12,000 validation predictions and 31 December inputs cleanly. Thanks for watching!"
