# Freight Rate Prediction Solution

End-to-end machine learning pipeline for the Spotter Machine Learning Engineer assessment, predicting truckload freight rates (`posted_rate`) across future horizons (Nov–Dec 2025) and unseen cold-start cities.

## Key Results (3-Fold Expanding-Window Spatio-Temporal CV)

Each validation fold simultaneously holds out a **2-month future horizon** (including a quarter-end month) and **8 unseen cold-start cities** (~25% unseen-city loads), with all outlier detection, imputation, and encoding fit strictly inside each training fold.

| Model | Mean RMSE ($) | Mean MAE ($) | Mean MAPE (%) | Mean MdAPE (%) | Mean R² | Seen-City MAPE | Unseen-City MAPE | Quarter-End MAPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Trap LightGBM (raw + `quote_signal`) | $277.42 | $160.46 | 7.468% | 5.131% | 0.95672 | 7.832% | 6.406% | 7.885% |
| Clean Pure LightGBM | $80.78 | $56.41 | 2.388% | 2.088% | 0.99643 | 2.319% | 2.598% | 2.634% |
| Clean Pure XGBoost | $98.15 | $65.82 | 2.733% | 2.311% | 0.99461 | 2.436% | 3.626% | 2.967% |
| Spatial-Temporal GAM + Shrunk Lanes | $44.71 | $30.50 | 1.282% | 1.081% | 0.99895 | 1.230% | 1.437% | 1.290% |
| Hybrid GAM + LightGBM Residual | $44.50 | $30.37 | 1.274% | 1.075% | 0.99896 | 1.222% | 1.429% | 1.283% |
| **Final Hybrid GAM + LGBM/XGB Ensemble** | **$44.45** | **$30.35** | **1.274%** | **1.075%** | **0.99896** | **1.222%** | **1.429%** | **1.282%** |

## Summary of Data Findings & Modeling Architecture

1. **Adversarial `quote_signal` Leakage Removed**: Leaks `rate/mile` positively in Jan/Feb/Mar/Jun/Sep (`r ≈ +0.99`), sign-flips (`~4.15 - rate/mile`, `r ≈ -0.99`) in Apr/May/Jul/Oct, and collapses to pure noise in August (`r = -0.02`) and Nov–Dec validation. Dropped entirely.
2. **Target Corruption Filtering**: 677 training rows (1.41%) exhibit bimodal multiplicative rate corruption (`0.18x–0.43x` and `2.21x–5.10x`), cleanly removed in-fold via an L1 LightGBM residual detector (`|log_resid| < 0.35`).
3. **Weight & Market Index Cleaning**: Negative weights (292 train, 145 val) are sign-flip errors recovered via `abs(weight)`; missing weights are imputed using training median. Missing `market_index` values (374 train, 249 val) are imputed with the same-day cross-load mean (denoising load-level jitter while retaining `mkt_dev` when observed).
4. **Spatial Cold-Start Generalization**: Validation introduces 8 unseen cities (12.06% of loads). A multi-scale normalized 2D RBF spatial surface over `(lat, lon)` combined with L2-regularized city effects and Empirical-Bayes shrunk corridor/lane effects generalizes smoothly to unseen origins/destinations.
5. **Extrapolative Temporal Modeling**: Pure tree models cannot extrapolate the `+7%/yr` upward drift or equipment-differentiated quarter-end linear ramps (`Dry Van +2.5%`, `Reefer +5.1%`, `Flatbed +8.0%` across months 3, 6, 9, and 12). Stage 1 fits an extrapolative `SpatialTemporalGAM` in `log(posted_rate)` space; Stage 2 boosts 5-fold out-of-fold log-residuals with regularized LightGBM + XGBoost (excluding raw `doy` and city IDs from trees).

## Project Structure

```text
.
├── data/
│   ├── train_test.csv                       # Labeled development data (Jan-Oct 2025, 48,000 loads)
│   ├── validation.csv                       # Unlabeled validation loads (Nov-Dec 2025, 12,000 loads)
│   ├── validation_predictions_template.csv  # Prediction ID template
│   └── december_chart_inputs.csv            # Completed 31-day fixed December 2025 predictions
├── src/
│   ├── features.py                          # Cleaning, leakage removal, L1 outlier filter, feature engineering
│   ├── models.py                            # SpatialTemporalGAM + HybridFreightRateModel
│   ├── validation.py                        # 3-fold expanding-window spatio-temporal CV benchmark
│   └── train_predict.py                     # End-to-end training and prediction CLI
├── tests/
│   └── test_pipeline.py                     # Unit & integration tests (cleaning, cold-start, scorer)
├── reports/
│   ├── Freight_Rate_ML_Report.docx          # Written report with validation methodology & December chart
│   ├── loom_walkthrough_script.md           # 2-3 minute Loom walkthrough talking points
│   ├── cv_benchmark_results.csv             # Per-fold CV metrics across all 6 models
│   └── figures/                             # Diagnostic EDA and benchmark charts
├── scorer_results/
│   └── candidate_december.png               # Verified December 2025 chart produced by score.py
├── validation_predictions.csv               # Final 12,000 validation predictions (load_id,predicted_rate)
├── score.py                                 # Official validation and chart scorer
├── requirements.txt                         # Python dependencies
└── README.md                                # Setup and run instructions
```

## Setup & Reproduction

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Run full 3-fold spatio-temporal CV benchmark + train final model + generate predictions
python -m src.train_predict --validate

# (Optional: skip CV benchmark and only train & predict in ~15 seconds)
python -m src.train_predict

# 3. Validate final submission files and generate scorer_results/candidate_december.png
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv

# 4. Run automated unit & integration tests
python -m pytest -v
```

Expected scorer output:
```text
Validated 12,000 final predictions.
Validated 31 fixed December predictions.
Created chart: scorer_results/candidate_december.png
Final validation metrics are calculated by Spotter after submission.
```
