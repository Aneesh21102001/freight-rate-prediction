"""Automated unit and integration tests for the freight rate ML pipeline."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

import score
from src.features import (
    build_city_coordinate_lookup,
    detect_inliers_l1,
    fit_fallback_market_model,
    preprocess_features,
)
from src.models import HybridFreightRateModel, SpatialTemporalGAM


def _make_synthetic_loads(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cities = {
        "Dallas": (31.83, -94.38),
        "Atlanta": (34.85, -86.29),
        "Detroit": (43.62, -84.05),
        "Richmond": (38.09, -76.79),
        "Lexington": (36.99, -85.00),
        "Fort Wayne": (41.32, -85.36),
    }
    names = list(cities.keys())
    p_idx = rng.integers(0, len(names), size=n)
    d_idx = (p_idx + rng.integers(1, len(names), size=n)) % len(names)
    pickups = [names[i] for i in p_idx]
    deliveries = [names[i] for i in d_idx]
    p_lat = np.array([cities[c][0] for c in pickups])
    p_lon = np.array([cities[c][1] for c in pickups])
    d_lat = np.array([cities[c][0] for c in deliveries])
    d_lon = np.array([cities[c][1] for c in deliveries])
    dist = rng.uniform(200.0, 1500.0, size=n)
    weight = rng.uniform(18_000.0, 44_000.0, size=n)
    eq = rng.choice(["Dry Van", "Flatbed", "Reefer"], size=n)
    dates = pd.date_range("2025-01-01", "2025-10-31", freq="D")
    dt = rng.choice(dates, size=n)
    mkt = 1.0 + 0.1 * np.sin(2 * np.pi * pd.to_datetime(dt).dayofyear / 365.0) + rng.normal(0, 0.02, size=n)
    eq_mult = np.where(eq == "Reefer", 1.13, np.where(eq == "Flatbed", 1.08, 1.0))
    rate = dist * 2.0 * eq_mult * (1.0 + 0.002 * (weight - 30_000.0) / 1000.0) * (1.0 + 0.15 * (mkt - 1.0))
    rate *= np.exp(rng.normal(0, 0.015, size=n))

    return pd.DataFrame(
        {
            "load_id": [f"SYN-{i:05d}" for i in range(n)],
            "pickup": pickups,
            "delivery": deliveries,
            "pickup_lat": p_lat,
            "pickup_lon": p_lon,
            "delivery_lat": d_lat,
            "delivery_lon": d_lon,
            "distance": dist,
            "equipment": eq,
            "weight": weight,
            "date": pd.to_datetime(dt).strftime("%Y-%m-%d"),
            "market_index": mkt,
            "quote_signal": rng.normal(2.05, 0.22, size=n),
            "posted_rate": rate,
        }
    )


def test_quote_signal_dropped_and_cleaning_invariants() -> None:
    df = _make_synthetic_loads(40, seed=1)
    df.loc[0, "weight"] = -34_500.0
    df.loc[1, "weight"] = np.nan
    df.loc[2, "market_index"] = np.nan

    df["date_dt"] = pd.to_datetime(df["date"])
    daily_mkt = df.groupby("date_dt")["market_index"].mean().to_dict()
    fallback = fit_fallback_market_model(df)

    proc = preprocess_features(
        df.drop(columns=["date_dt"]),
        daily_mkt_map=daily_mkt,
        weight_median=31_000.0,
        fallback_mkt_model=fallback,
    )

    assert "quote_signal" not in proc.columns
    assert proc.loc[0, "abs_weight_imp"] == 34_500.0
    assert proc.loc[0, "weight_was_neg"] == 1.0
    assert proc.loc[1, "abs_weight_imp"] == 31_000.0
    assert proc.loc[1, "weight_was_na"] == 1.0
    assert np.isfinite(proc.loc[2, "mkt_clean"])
    assert proc.loc[2, "mkt_dev"] == 0.0
    assert proc["abs_weight_imp"].isna().sum() == 0
    assert proc["mkt_clean"].isna().sum() == 0


def test_quarter_end_ramp_and_fallback_market_index() -> None:
    train_df = _make_synthetic_loads(80, seed=2)
    fallback = fit_fallback_market_model(train_df)
    coords = build_city_coordinate_lookup(train_df)

    probe = pd.DataFrame(
        {
            "pickup": ["Lexington"] * 4,
            "delivery": ["Fort Wayne"] * 4,
            "distance": [360.0] * 4,
            "equipment": ["Dry Van"] * 4,
            "weight": [32_000.0] * 4,
            "date": ["2025-11-15", "2025-12-01", "2025-12-16", "2025-12-31"],
        }
    )
    proc = preprocess_features(
        probe,
        daily_mkt_map={},
        weight_median=31_000.0,
        fallback_mkt_model=fallback,
        city_coords=coords,
    )

    assert proc["is_qe"].tolist() == [0.0, 1.0, 1.0, 1.0]
    assert np.isclose(proc.loc[0, "qe_prog"], 0.0)
    assert np.isclose(proc.loc[1, "qe_prog"], 0.0)
    assert np.isclose(proc.loc[2, "qe_prog"], 0.5)
    assert np.isclose(proc.loc[3, "qe_prog"], 1.0)
    assert np.isfinite(proc["daily_mkt"]).all()
    assert np.isclose(proc.loc[0, "pickup_lat"], 36.99)


def test_l1_outlier_detector_flags_corrupted_rates() -> None:
    df = _make_synthetic_loads(400, seed=3)
    df.loc[[0, 1, 2], "posted_rate"] *= 0.25
    df.loc[[3, 4, 5], "posted_rate"] *= 4.0

    df["date_dt"] = pd.to_datetime(df["date"])
    daily_mkt = df.groupby("date_dt")["market_index"].mean().to_dict()
    proc = preprocess_features(df.drop(columns=["date_dt"]), daily_mkt, weight_median=31_000.0)

    inliers = detect_inliers_l1(proc, threshold=0.35)
    assert not inliers[:6].any(), "Injected 0.25x and 4.0x corrupted rates must be flagged."
    assert inliers[6:].mean() > 0.98, "Clean synthetic loads should be retained."


def test_models_generalize_to_unseen_cold_start_cities() -> None:
    df = _make_synthetic_loads(350, seed=4)
    df["date_dt"] = pd.to_datetime(df["date"])
    daily_mkt = df.groupby("date_dt")["market_index"].mean().to_dict()
    fallback = fit_fallback_market_model(df)
    proc = preprocess_features(
        df.drop(columns=["date_dt"]), daily_mkt, weight_median=31_000.0, fallback_mkt_model=fallback
    )

    gam = SpatialTemporalGAM().fit(proc, np.log(proc["posted_rate"].values))
    hybrid = HybridFreightRateModel(n_oof_folds=3, n_jobs=2).fit(proc)

    unseen = pd.DataFrame(
        {
            "pickup": ["Laredo", "Chicago"],
            "delivery": ["Charlotte", "San Diego"],
            "pickup_lat": [25.50, 40.51],
            "pickup_lon": [-97.23, -86.87],
            "delivery_lat": [34.65, 32.01],
            "delivery_lon": [-81.47, -116.90],
            "distance": [1100.0, 1950.0],
            "equipment": ["Dry Van", "Reefer"],
            "weight": [-32_000.0, np.nan],
            "date": ["2025-12-10", "2025-12-28"],
            "market_index": [0.95, np.nan],
        }
    )
    unseen_proc = preprocess_features(
        unseen, daily_mkt, weight_median=31_000.0, fallback_mkt_model=fallback
    )

    p_gam = gam.predict(unseen_proc)
    p_hyb = hybrid.predict(unseen_proc)
    assert np.isfinite(p_gam).all() and (p_gam > 500).all()
    assert np.isfinite(p_hyb).all() and (p_hyb > 500).all()
    # Longer Reefer haul should be substantially more expensive than shorter Dry Van haul
    assert p_hyb[1] > p_hyb[0]


def test_submission_artifacts_pass_official_scorer() -> None:
    val_preds = score.read_csv(Path("validation_predictions.csv"), "predictions")
    score.validate_predictions(val_preds)
    assert val_preds["predicted_rate"].between(100.0, 12_000.0).all()

    dec_df = score.read_csv(Path("data/december_chart_inputs.csv"), "December predictions")
    validated_dec = score.validate_december(dec_df)
    assert len(validated_dec) == 31
    # Quarter-end ramp + upward drift should lift Dec 31 above Dec 1
    assert validated_dec["predicted_rate"].iloc[-1] > validated_dec["predicted_rate"].iloc[0]

    assert Path("scorer_results/candidate_december.png").stat().st_size > 10_000
    assert Path("reports/Freight_Rate_ML_Report.docx").stat().st_size > 100_000
