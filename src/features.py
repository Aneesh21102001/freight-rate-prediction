"""Data cleaning, leakage removal, outlier filtering, and feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import lightgbm as lgb


def haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in statute miles."""
    radius = 3958.8
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * radius * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def make_mkt_calendar_features(dt_series: pd.Series) -> pd.DataFrame:
    """Calendar harmonic basis for predicting daily market_index when unobserved."""
    doy = dt_series.dt.dayofyear.astype(float)
    dow = dt_series.dt.dayofweek.astype(float)
    return pd.DataFrame(
        {
            "sin_y1": np.sin(2.0 * np.pi * doy / 365.0),
            "cos_y1": np.cos(2.0 * np.pi * doy / 365.0),
            "sin_y2": np.sin(4.0 * np.pi * doy / 365.0),
            "cos_y2": np.cos(4.0 * np.pi * doy / 365.0),
            "sin_w1": np.sin(2.0 * np.pi * dow / 7.0),
            "cos_w1": np.cos(2.0 * np.pi * dow / 7.0),
        },
        index=dt_series.index,
    )


def fit_fallback_market_model(df: pd.DataFrame) -> Ridge:
    """Fit a smooth harmonic fallback model for daily market_index."""
    tmp = df.copy()
    tmp["date_dt"] = pd.to_datetime(tmp["date"])
    daily = tmp.groupby("date_dt")["market_index"].mean().dropna().reset_index()
    X = make_mkt_calendar_features(daily["date_dt"])
    model = Ridge(alpha=1e-2)
    model.fit(X, daily["market_index"].values)
    return model


def build_city_coordinate_lookup(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Extract deterministic city -> (lat, lon) mapping from labeled/unlabeled load data."""
    p = df[["pickup", "pickup_lat", "pickup_lon"]].rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    d = df[["delivery", "delivery_lat", "delivery_lon"]].rename(
        columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
    )
    cities = pd.concat([p, d], ignore_index=True).drop_duplicates(subset=["city"])
    return {
        str(row["city"]): (float(row["lat"]), float(row["lon"]))
        for _, row in cities.iterrows()
    }


def preprocess_features(
    df: pd.DataFrame,
    daily_mkt_map: dict[pd.Timestamp, float],
    weight_median: float,
    fallback_mkt_model: Ridge | None = None,
    city_coords: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """
    Clean data-quality issues and engineer spatio-temporal load features.

    Explicitly excludes `quote_signal`, which exhibits adversarial monthly
    sign-flipping in training and collapses to pure noise in August and
    the Nov-Dec validation window.
    """
    d = df.copy()
    if "quote_signal" in d.columns:
        d = d.drop(columns=["quote_signal"])

    # Fill coordinates if absent (e.g. december_chart_inputs.csv)
    if city_coords is not None:
        if "pickup_lat" not in d.columns:
            d["pickup_lat"] = d["pickup"].map(lambda c: city_coords[c][0])
            d["pickup_lon"] = d["pickup"].map(lambda c: city_coords[c][1])
        if "delivery_lat" not in d.columns:
            d["delivery_lat"] = d["delivery"].map(lambda c: city_coords[c][0])
            d["delivery_lon"] = d["delivery"].map(lambda c: city_coords[c][1])

    # Calendar parsing
    d["date_dt"] = pd.to_datetime(d["date"])
    d["doy"] = d["date_dt"].dt.dayofyear.astype(float)
    d["dow"] = d["date_dt"].dt.dayofweek.astype(int)
    d["month"] = d["date_dt"].dt.month.astype(int)
    d["dom"] = d["date_dt"].dt.day.astype(float)
    d["days_in_m"] = d["date_dt"].dt.days_in_month.astype(float)

    # Quarter-end linear ramp (months 3, 6, 9, 12)
    d["is_qe"] = d["month"].isin([3, 6, 9, 12]).astype(float)
    d["qe_prog"] = d["is_qe"] * ((d["dom"] - 1.0) / (d["days_in_m"] - 1.0))

    # Weight cleaning: recover negative sign-flip errors via abs(), impute missing with train median
    d["weight_was_neg"] = (d["weight"] < 0).astype(float)
    d["weight_was_na"] = d["weight"].isna().astype(float)
    d["abs_weight"] = d["weight"].abs()
    d["abs_weight_imp"] = d["abs_weight"].fillna(weight_median)

    # Market index cleaning: denoise to daily mean and impute missing load-level values
    d["daily_mkt"] = d["date_dt"].map(daily_mkt_map)
    if d["daily_mkt"].isna().any():
        if fallback_mkt_model is None:
            raise ValueError("Missing daily_mkt values and no fallback_mkt_model provided.")
        na_mask = d["daily_mkt"].isna()
        d.loc[na_mask, "daily_mkt"] = fallback_mkt_model.predict(
            make_mkt_calendar_features(d.loc[na_mask, "date_dt"])
        )

    if "market_index" in d.columns:
        d["mkt_was_na"] = d["market_index"].isna().astype(float)
        d["mkt_clean"] = d["market_index"].fillna(d["daily_mkt"])
    else:
        d["mkt_was_na"] = 1.0
        d["mkt_clean"] = d["daily_mkt"]
    d["mkt_dev"] = d["mkt_clean"] - d["daily_mkt"]

    # Spatial & geometric features (critical for unseen cold-start cities)
    d["haversine"] = haversine_miles(
        d["pickup_lat"].values,
        d["pickup_lon"].values,
        d["delivery_lat"].values,
        d["delivery_lon"].values,
    )
    d["circuity"] = d["distance"].values / np.clip(d["haversine"].values, 1.0, None)
    d["dlat"] = d["delivery_lat"] - d["pickup_lat"]
    d["dlon"] = d["delivery_lon"] - d["pickup_lon"]
    d["mean_lat"] = 0.5 * (d["pickup_lat"] + d["delivery_lat"])
    d["mean_lon"] = 0.5 * (d["pickup_lon"] + d["delivery_lon"])
    bearing = np.arctan2(d["dlon"].values, d["dlat"].values)
    d["sin_bearing"] = np.sin(bearing)
    d["cos_bearing"] = np.cos(bearing)

    # Trend & cyclic calendar harmonics
    d["trend"] = d["doy"] / 365.0
    d["sin_y1"] = np.sin(2.0 * np.pi * d["doy"] / 365.0)
    d["cos_y1"] = np.cos(2.0 * np.pi * d["doy"] / 365.0)
    d["sin_y2"] = np.sin(4.0 * np.pi * d["doy"] / 365.0)
    d["cos_y2"] = np.cos(4.0 * np.pi * d["doy"] / 365.0)
    d["sin_w1"] = np.sin(2.0 * np.pi * d["dow"] / 7.0)
    d["cos_w1"] = np.cos(2.0 * np.pi * d["dow"] / 7.0)
    d["sin_w2"] = np.sin(4.0 * np.pi * d["dow"] / 7.0)
    d["cos_w2"] = np.cos(4.0 * np.pi * d["dow"] / 7.0)

    # Directed lane & undirected corridor keys
    p_str = d["pickup"].astype(str)
    del_str = d["delivery"].astype(str)
    d["lane"] = p_str + "->" + del_str
    d["corridor"] = np.where(p_str < del_str, p_str + "<->" + del_str, del_str + "<->" + p_str)
    return d


def detect_inliers_l1(df_tr: pd.DataFrame, threshold: float = 0.35, random_state: int = 42) -> np.ndarray:
    """
    Identify clean training observations via a robust L1 (MAE) LightGBM baseline
    in log(posted_rate) space.

    Trained strictly inside each training fold without `quote_signal`. Because
    corrupted labels are multiplicatively shifted (~0.18x-0.43x or 2.21x-5.10x),
    inliers have |log_resid| < 0.20 while outliers have |log_resid| > 0.79,
    leaving a wide separation band around threshold = 0.35.
    """
    cols = [
        "distance",
        "abs_weight_imp",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "mkt_clean",
        "doy",
        "dow",
        "qe_prog",
        "equipment",
    ]
    X = df_tr[cols].copy()
    X["equipment"] = pd.Categorical(X["equipment"], categories=["Dry Van", "Flatbed", "Reefer"])
    y_log = np.log(df_tr["posted_rate"].values)

    detector = lgb.LGBMRegressor(
        objective="mae",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=63,
        random_state=random_state,
        verbose=-1,
        n_jobs=-1,
    )
    detector.fit(X, y_log)
    resid = np.abs(y_log - detector.predict(X))
    return resid < threshold
