"""End-to-end training, validation, and final prediction CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from src.features import (
    build_city_coordinate_lookup,
    detect_inliers_l1,
    fit_fallback_market_model,
    preprocess_features,
)
from src.models import HybridFreightRateModel
from src.validation import run_spatiotemporal_cv


def train_and_predict(
    train_path: Path = Path("data/train_test.csv"),
    val_path: Path = Path("data/validation.csv"),
    template_path: Path = Path("data/validation_predictions_template.csv"),
    december_path: Path = Path("data/december_chart_inputs.csv"),
    output_val_preds: Path = Path("validation_predictions.csv"),
    output_december: Path = Path("data/december_chart_inputs.csv"),
    run_cv: bool = False,
) -> None:
    if run_cv:
        print("Running 3-fold expanding-window spatio-temporal CV benchmark...")
        run_spatiotemporal_cv(train_csv=train_path)

    print("\nLoading datasets...")
    raw_train = pd.read_csv(train_path)
    raw_val = pd.read_csv(val_path)
    template = pd.read_csv(template_path)
    dec_inputs = pd.read_csv(december_path)

    raw_train["date_dt"] = pd.to_datetime(raw_train["date"])
    raw_val["date_dt"] = pd.to_datetime(raw_val["date"])

    # Compute deterministic lookups and imputers
    weight_median = float(raw_train["weight"].abs().median())
    city_coords = build_city_coordinate_lookup(pd.concat([raw_train, raw_val], ignore_index=True))
    fallback_mkt_model = fit_fallback_market_model(raw_train)

    tr_daily_mkt = raw_train.groupby("date_dt")["market_index"].mean().to_dict()
    va_daily_mkt = raw_val.groupby("date_dt")["market_index"].mean().to_dict()
    combined_daily_mkt = {**tr_daily_mkt, **va_daily_mkt}

    # Preprocess train and filter corrupted target outliers robustly without quote_signal
    tr_proc = preprocess_features(
        raw_train,
        daily_mkt_map=tr_daily_mkt,
        weight_median=weight_median,
        fallback_mkt_model=fallback_mkt_model,
        city_coords=city_coords,
    )
    inlier_mask = detect_inliers_l1(tr_proc, threshold=0.35)
    tr_clean = tr_proc[inlier_mask].copy().reset_index(drop=True)
    n_outliers = int((~inlier_mask).sum())
    print(
        f"Training data cleaned: {len(tr_clean):,} inliers retained, "
        f"{n_outliers:,} corrupted target outliers removed ({n_outliers/len(tr_proc)*100:.2f}%)."
    )

    # Fit final Hybrid Spatial-Temporal GAM + Residual GBDT Ensemble on all clean training data
    print("Training final HybridFreightRateModel (Spatial-Temporal GAM + LightGBM/XGBoost residual ensemble)...")
    model = HybridFreightRateModel(n_jobs=4).fit(tr_clean)
    print(f"Final model trained. Stage-1 OOF log-residual std = {model.oof_resid_std:.5f}")

    # Predict 12,000 validation loads
    va_proc = preprocess_features(
        raw_val,
        daily_mkt_map=va_daily_mkt,
        weight_median=weight_median,
        fallback_mkt_model=fallback_mkt_model,
        city_coords=city_coords,
    )
    val_preds = model.predict(va_proc)

    pred_map = pd.Series(val_preds, index=raw_val["load_id"].astype(str))
    out_val = template[["load_id"]].copy()
    out_val["predicted_rate"] = np.round(out_val["load_id"].astype(str).map(pred_map).values, 2)
    out_val.to_csv(output_val_preds, index=False)
    print(f"\nSaved {len(out_val):,} validation predictions to {output_val_preds}")

    # Sanity audit on validation predictions
    tr_cities = set(raw_train["pickup"].unique())
    unseen_mask = ~raw_val["pickup"].isin(tr_cities) | ~raw_val["delivery"].isin(tr_cities)
    val_rpm = out_val["predicted_rate"].values / raw_val["distance"].values
    print(
        f"Validation predictions summary: min=${out_val['predicted_rate'].min():.2f}, "
        f"median=${out_val['predicted_rate'].median():.2f}, "
        f"mean=${out_val['predicted_rate'].mean():.2f}, "
        f"max=${out_val['predicted_rate'].max():.2f}"
    )
    print(
        f"Validation predicted RPM: seen-cities median=${np.median(val_rpm[~unseen_mask]):.3f}/mi, "
        f"unseen-cities median=${np.median(val_rpm[unseen_mask]):.3f}/mi"
    )
    val_months = raw_val["date_dt"].dt.month
    print(
        f"Validation predicted mean RPM: Nov=${val_rpm[val_months==11].mean():.3f}/mi, "
        f"Dec=${val_rpm[val_months==12].mean():.3f}/mi"
    )

    # Predict fixed December chart inputs (Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb)
    dec_proc = preprocess_features(
        dec_inputs.drop(columns=["predicted_rate"], errors="ignore"),
        daily_mkt_map=combined_daily_mkt,
        weight_median=weight_median,
        fallback_mkt_model=fallback_mkt_model,
        city_coords=city_coords,
    )
    dec_preds = model.predict(dec_proc)
    out_dec = dec_inputs[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    out_dec["predicted_rate"] = np.round(dec_preds, 2)
    out_dec.to_csv(output_december, index=False)
    print(f"\nSaved {len(out_dec)} December chart predictions to {output_december}")
    print(
        f"December chart summary: Dec 1=${out_dec['predicted_rate'].iloc[0]:.2f}, "
        f"min=${out_dec['predicted_rate'].min():.2f}, "
        f"max=${out_dec['predicted_rate'].max():.2f}, "
        f"Dec 31=${out_dec['predicted_rate'].iloc[-1]:.2f}"
    )
    print(out_dec[["date", "predicted_rate"]].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train freight rate model and generate predictions.")
    parser.add_argument("--validate", action="store_true", help="Also run 3-fold spatio-temporal CV benchmark.")
    parser.add_argument("--train-csv", type=Path, default=Path("data/train_test.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("data/validation.csv"))
    parser.add_argument("--template-csv", type=Path, default=Path("data/validation_predictions_template.csv"))
    parser.add_argument("--december-csv", type=Path, default=Path("data/december_chart_inputs.csv"))
    parser.add_argument("--output-predictions", type=Path, default=Path("validation_predictions.csv"))
    parser.add_argument("--output-december", type=Path, default=Path("data/december_chart_inputs.csv"))
    args = parser.parse_args()

    train_and_predict(
        train_path=args.train_csv,
        val_path=args.val_csv,
        template_path=args.template_csv,
        december_path=args.december_csv,
        output_val_preds=args.output_predictions,
        output_december=args.output_december,
        run_cv=args.validate,
    )


if __name__ == "__main__":
    main()
