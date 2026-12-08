"""Model architectures: Spatial-Temporal GAM and Hybrid GAM + Residual GBDT Ensemble."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
import lightgbm as lgb
import xgboost as xgb


RESIDUAL_GBDT_FEATURES = [
    "distance",
    "abs_weight_imp",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "haversine",
    "circuity",
    "dlat",
    "dlon",
    "mean_lat",
    "mean_lon",
    "sin_bearing",
    "cos_bearing",
    "daily_mkt",
    "mkt_dev",
    "dow",
    "sin_w1",
    "cos_w1",
    "sin_y1",
    "cos_y1",
    "qe_prog",
    "equipment",
]

EQUIPMENT_CATEGORIES = ["Dry Van", "Flatbed", "Reefer"]


class SpatialTemporalGAM:
    """
    Stage 1 Extrapolative Hierarchical Parametric Model in log(posted_rate) space.

    Key design properties:
    1. Smooth cubic B-splines for log(distance) and abs(weight) capture nonlinear
       short-haul fixed costs and saturating weight premia.
    2. Explicit linear trend + 1st annual harmonic + weekly harmonic + equipment-specific
       quarter-end linear ramps extrapolate cleanly into Nov-Dec 2025 (unlike pure trees).
    3. Multi-scale normalized 2D RBF spatial surface over city coordinates generalizes
       smoothly to the 8 unseen cold-start cities in validation.csv.
    4. L2-regularized city effects + Empirical-Bayes shrunk corridor (A<->B) and directed
       lane (A->B) random effects capture lane-specific premia while shrinking cleanly to
       zero on unseen lanes.
    """

    def __init__(
        self,
        rbf_sigma: float = 4.0,
        alpha_global: float = 0.5,
        alpha_city: float = 10.0,
        shrink_corr: float = 5.0,
        shrink_lane: float = 4.0,
    ) -> None:
        self.rbf_sigma = rbf_sigma
        self.alpha_global = alpha_global
        self.alpha_city = alpha_city
        self.shrink_corr = shrink_corr
        self.shrink_lane = shrink_lane

    def _build_dense(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        log_d = np.log(df[["distance"]].values)
        w = df[["abs_weight_imp"]].values
        if fit:
            self.sp_d = SplineTransformer(
                n_knots=14, degree=3, include_bias=False, extrapolation="linear"
            )
            self.sp_w = SplineTransformer(
                n_knots=12, degree=3, include_bias=False, extrapolation="linear"
            )
            X_d = self.sp_d.fit_transform(log_d)
            X_w = self.sp_w.fit_transform(w)
            city_coords = pd.concat(
                [
                    df[["pickup_lat", "pickup_lon"]].rename(
                        columns={"pickup_lat": "lat", "pickup_lon": "lon"}
                    ),
                    df[["delivery_lat", "delivery_lon"]].rename(
                        columns={"delivery_lat": "lat", "delivery_lon": "lon"}
                    ),
                ],
                ignore_index=True,
            ).drop_duplicates().values
            self.rbf_centers = city_coords
        else:
            X_d = self.sp_d.transform(log_d)
            X_w = self.sp_w.transform(w)

        p_xy = df[["pickup_lat", "pickup_lon"]].values
        d_xy = df[["delivery_lat", "delivery_lon"]].values
        p_dist = cdist(p_xy, self.rbf_centers)
        d_dist = cdist(d_xy, self.rbf_centers)

        rbf_p1 = np.exp(-0.5 * (p_dist / self.rbf_sigma) ** 2)
        rbf_d1 = np.exp(-0.5 * (d_dist / self.rbf_sigma) ** 2)
        rbf_p2 = np.exp(-0.5 * (p_dist / (self.rbf_sigma * 2.5)) ** 2)
        rbf_d2 = np.exp(-0.5 * (d_dist / (self.rbf_sigma * 2.5)) ** 2)

        rbf_p1 /= rbf_p1.sum(axis=1, keepdims=True) + 1e-8
        rbf_d1 /= rbf_d1.sum(axis=1, keepdims=True) + 1e-8
        rbf_p2 /= rbf_p2.sum(axis=1, keepdims=True) + 1e-8
        rbf_d2 /= rbf_d2.sum(axis=1, keepdims=True) + 1e-8

        eq_fb = (df["equipment"] == "Flatbed").astype(float).values
        eq_rf = (df["equipment"] == "Reefer").astype(float).values
        eq_dv = (df["equipment"] == "Dry Van").astype(float).values

        num_feats = np.column_stack(
            [
                1.0 / df["distance"].values,
                df["distance"].values / 1000.0,
                eq_fb,
                eq_rf,
                df["daily_mkt"].values,
                df["mkt_dev"].values,
                df["trend"].values,
                df["sin_y1"].values,
                df["cos_y1"].values,
                df["sin_w1"].values,
                df["cos_w1"].values,
                df["qe_prog"].values * eq_dv,
                df["qe_prog"].values * eq_fb,
                df["qe_prog"].values * eq_rf,
                df["pickup_lat"].values / 40.0,
                df["pickup_lon"].values / 100.0,
                df["delivery_lat"].values / 40.0,
                df["delivery_lon"].values / 100.0,
            ]
        )

        X_global = np.hstack([X_d, X_w, num_feats, rbf_p1, rbf_d1, rbf_p2, rbf_d2])
        if fit:
            self.scaler = StandardScaler()
            X_global = self.scaler.fit_transform(X_global)
            self.ohe_city = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            X_city = self.ohe_city.fit_transform(df[["pickup", "delivery"]])
        else:
            X_global = self.scaler.transform(X_global)
            X_city = self.ohe_city.transform(df[["pickup", "delivery"]])

        return np.hstack(
            [
                X_global / np.sqrt(self.alpha_global),
                X_city / np.sqrt(self.alpha_city),
            ]
        )

    def fit(self, df: pd.DataFrame, y_log: np.ndarray) -> "SpatialTemporalGAM":
        X = self._build_dense(df, fit=True)
        self.model = Ridge(alpha=1.0, solver="cholesky")
        self.model.fit(X, y_log)

        r1 = y_log - self.model.predict(X)
        tmp = pd.DataFrame(
            {"corridor": df["corridor"].values, "lane": df["lane"].values, "r1": r1}
        )
        corr_stats = tmp.groupby("corridor")["r1"].agg(["count", "sum"])
        self.corr_map = (
            corr_stats["sum"] / (corr_stats["count"] + self.shrink_corr)
        ).to_dict()

        r2 = r1 - tmp["corridor"].map(self.corr_map).fillna(0.0).values
        tmp["r2"] = r2
        lane_stats = tmp.groupby("lane")["r2"].agg(["count", "sum"])
        self.lane_map = (
            lane_stats["sum"] / (lane_stats["count"] + self.shrink_lane)
        ).to_dict()
        return self

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        X = self._build_dense(df, fit=False)
        base = self.model.predict(X)
        corr_eff = df["corridor"].map(self.corr_map).fillna(0.0).values
        lane_eff = df["lane"].map(self.lane_map).fillna(0.0).values
        return base + corr_eff + lane_eff

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(df))


class HybridFreightRateModel:
    """
    Two-stage residual-boosted freight rate predictor:
    - Stage 1: SpatialTemporalGAM fit in log(posted_rate) space.
    - Stage 2: Regularized LightGBM + XGBoost ensemble trained on 5-fold out-of-fold
      Stage 1 log-residuals using continuous spatial/load/market/calendar features
      (explicitly excluding raw day-of-year and raw city IDs to preserve trend
      extrapolation and cold-start city generalization).
    """

    def __init__(
        self,
        gam_params: dict | None = None,
        n_oof_folds: int = 5,
        lgb_weight: float = 0.5,
        xgb_weight: float = 0.5,
        random_state: int = 42,
        n_jobs: int = 4,
    ) -> None:
        self.gam_params = gam_params or dict(
            rbf_sigma=4.0,
            alpha_global=0.5,
            alpha_city=10.0,
            shrink_corr=5.0,
            shrink_lane=4.0,
        )
        self.n_oof_folds = n_oof_folds
        self.lgb_weight = lgb_weight
        self.xgb_weight = xgb_weight
        self.random_state = random_state
        self.n_jobs = n_jobs

    @staticmethod
    def _prep_gbdt_frame(df: pd.DataFrame) -> pd.DataFrame:
        X = df[RESIDUAL_GBDT_FEATURES].copy()
        X["equipment"] = pd.Categorical(X["equipment"], categories=EQUIPMENT_CATEGORIES)
        return X

    def fit(self, df_clean: pd.DataFrame) -> "HybridFreightRateModel":
        y_log = np.log(df_clean["posted_rate"].values)

        # Stage 1: full GAM fit
        self.gam = SpatialTemporalGAM(**self.gam_params).fit(df_clean, y_log)

        # Out-of-fold Stage 1 predictions so Stage 2 learns true structural residuals
        kf = KFold(n_splits=self.n_oof_folds, shuffle=True, random_state=self.random_state)
        oof_log = np.zeros(len(df_clean))
        for tr_idx, va_idx in kf.split(df_clean):
            g_fold = SpatialTemporalGAM(**self.gam_params).fit(
                df_clean.iloc[tr_idx], y_log[tr_idx]
            )
            oof_log[va_idx] = g_fold.predict_log(df_clean.iloc[va_idx])
        resid_log = y_log - oof_log

        # Stage 2: regularized residual GBDT learners
        X_r = self._prep_gbdt_frame(df_clean)

        self.lgb_res = lgb.LGBMRegressor(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=self.random_state,
            verbose=-1,
            n_jobs=self.n_jobs,
        )
        self.lgb_res.fit(X_r, resid_log)

        self.xgb_res = xgb.XGBRegressor(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=5,
            min_child_weight=30,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            enable_categorical=True,
            max_cat_to_onehot=4,
            tree_method="hist",
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.xgb_res.fit(X_r, resid_log)

        # Record residual variance for diagnostics (exact exp() preserves median unbiasedness;
        # half-variance smearing is negligible ~0.01% at sigma ~0.015)
        self.oof_resid_std = float(np.std(resid_log))
        return self

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        base_log = self.gam.predict_log(df)
        X_r = self._prep_gbdt_frame(df)
        r_lgb = self.lgb_res.predict(X_r)
        r_xgb = self.xgb_res.predict(X_r)
        return base_log + self.lgb_weight * r_lgb + self.xgb_weight * r_xgb

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(df))
