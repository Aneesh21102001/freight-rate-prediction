"""3-Fold Expanding-Window Spatio-Temporal Validation Suite."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
import lightgbm as lgb
import xgboost as xgb

from src.features import detect_inliers_l1, preprocess_features
from src.models import (
    EQUIPMENT_CATEGORIES,
    HybridFreightRateModel,
    RESIDUAL_GBDT_FEATURES,
    SpatialTemporalGAM,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    ape = np.abs(y_true - y_pred) / y_true * 100.0
    return {
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MAPE%": float(np.mean(ape)),
        "MdAPE%": float(np.median(ape)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def run_spatiotemporal_cv(
    train_csv: Path = Path("data/train_test.csv"),
    save_results_csv: Path | None = Path("reports/cv_benchmark_results.csv"),
    save_chart: Path | None = Path("reports/figures/fig5_model_benchmark.png"),
) -> pd.DataFrame:
    """
    Evaluate six model architectures under 3-fold expanding-window spatio-temporal CV.

    Each fold simultaneously holds out:
      - A future 2-month horizon (matching Nov-Dec validation) containing a quarter-end month
      - 8 randomly selected unseen cities (simulating the 8 unseen cities in validation.csv)
    """
    raw_train = pd.read_csv(train_csv)
    raw_train["date_dt"] = pd.to_datetime(raw_train["date"])
    raw_train["month"] = raw_train["date_dt"].dt.month

    # Identify clean rows globally ONLY for clean validation metric evaluation;
    # every training fold runs its own strictly in-fold L1 outlier detector!
    all_mkt_map = raw_train.groupby("date_dt")["market_index"].mean().to_dict()
    tmp_all = preprocess_features(
        raw_train, all_mkt_map, float(raw_train["weight"].abs().median())
    )
    clean_eval_mask = detect_inliers_l1(tmp_all, threshold=0.35)

    all_cities = sorted(raw_train["pickup"].unique())
    rng = np.random.default_rng(42)
    shuffled_cities = list(rng.permutation(all_cities))
    folds = [
        {
            "name": "Fold 1 (May-Jun, Q2-end)",
            "train_months": [1, 2, 3, 4],
            "val_months": [5, 6],
            "holdout_cities": set(shuffled_cities[0:8]),
        },
        {
            "name": "Fold 2 (Aug-Sep, Q3-end)",
            "train_months": [1, 2, 3, 4, 5, 6, 7],
            "val_months": [8, 9],
            "holdout_cities": set(shuffled_cities[8:16]),
        },
        {
            "name": "Fold 3 (Sep-Oct, Latest)",
            "train_months": [1, 2, 3, 4, 5, 6, 7, 8],
            "val_months": [9, 10],
            "holdout_cities": set(shuffled_cities[16:24]),
        },
    ]

    pure_gbdt_cols = RESIDUAL_GBDT_FEATURES + ["doy", "pickup", "delivery"]
    rows = []

    for fold in folds:
        tr_mask = (
            raw_train["month"].isin(fold["train_months"])
            & ~raw_train["pickup"].isin(fold["holdout_cities"])
            & ~raw_train["delivery"].isin(fold["holdout_cities"])
        )
        va_mask = raw_train["month"].isin(fold["val_months"]) & clean_eval_mask

        tr_raw = raw_train[tr_mask].copy().reset_index(drop=True)
        va_raw = raw_train[va_mask].copy().reset_index(drop=True)

        tr_mkt_map = tr_raw.groupby("date_dt")["market_index"].mean().to_dict()
        va_mkt_map = (
            raw_train[raw_train["month"].isin(fold["val_months"])]
            .groupby("date_dt")["market_index"]
            .mean()
            .to_dict()
        )
        w_med = float(tr_raw["weight"].abs().median())

        tr = preprocess_features(tr_raw, tr_mkt_map, w_med)
        va = preprocess_features(va_raw, va_mkt_map, w_med)

        # Strict in-fold outlier filtering
        inliers = detect_inliers_l1(tr, threshold=0.35)
        tr_clean = tr[inliers].copy().reset_index(drop=True)
        y_tr_log = np.log(tr_clean["posted_rate"].values)
        y_va = va["posted_rate"].values

        is_unseen = (
            va["pickup"].isin(fold["holdout_cities"])
            | va["delivery"].isin(fold["holdout_cities"])
        ).values
        is_qe = (va["is_qe"] == 1.0).values

        # M0: Naive Trap LightGBM (raw features + quote_signal, no cleaning, dollar target)
        m0_cols = [
            "pickup",
            "delivery",
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
            "distance",
            "equipment",
            "weight",
            "market_index",
            "quote_signal",
        ]
        X0_tr = tr_raw[m0_cols].copy()
        X0_va = va_raw[m0_cols].copy()
        X0_tr["doy"] = tr["doy"].values
        X0_tr["dow"] = tr["dow"].values
        X0_va["doy"] = va["doy"].values
        X0_va["dow"] = va["dow"].values
        for col in ["pickup", "delivery", "equipment"]:
            cats = sorted(set(X0_tr[col].astype(str)) | set(X0_va[col].astype(str)))
            X0_tr[col] = pd.Categorical(X0_tr[col].astype(str), categories=cats)
            X0_va[col] = pd.Categorical(X0_va[col].astype(str), categories=cats)
        m0 = lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=63,
            random_state=42,
            verbose=-1,
            n_jobs=4,
        )
        m0.fit(X0_tr, tr_raw["posted_rate"].values)
        p0 = np.clip(m0.predict(X0_va), 1.0, None)

        # M1: Clean Pure LightGBM
        X1_tr = tr_clean[pure_gbdt_cols].copy()
        X1_va = va[pure_gbdt_cols].copy()
        for col in ["pickup", "delivery", "equipment"]:
            cats = sorted(set(X1_tr[col].astype(str)) | set(X1_va[col].astype(str)))
            X1_tr[col] = pd.Categorical(X1_tr[col].astype(str), categories=cats)
            X1_va[col] = pd.Categorical(X1_va[col].astype(str), categories=cats)
        m1 = lgb.LGBMRegressor(
            n_estimators=800,
            learning_rate=0.04,
            num_leaves=63,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            min_child_samples=20,
            random_state=42,
            verbose=-1,
            n_jobs=4,
        )
        m1.fit(X1_tr, y_tr_log)
        p1 = np.exp(m1.predict(X1_va))

        # M2: Clean Pure XGBoost
        m2 = xgb.XGBRegressor(
            n_estimators=600,
            learning_rate=0.04,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            enable_categorical=True,
            max_cat_to_onehot=4,
            tree_method="hist",
            random_state=42,
            n_jobs=4,
        )
        m2.fit(X1_tr, y_tr_log)
        p2 = np.exp(m2.predict(X1_va))

        # M3: Tuned Spatial-Temporal GAM + Shrunk Corridor/Lane Effects
        gam = SpatialTemporalGAM(
            rbf_sigma=4.0, alpha_global=0.5, alpha_city=10.0, shrink_corr=5.0, shrink_lane=4.0
        ).fit(tr_clean, y_tr_log)
        p3 = gam.predict(va)

        # M4 & M5: Hybrid GAM + Residual GBDT (LGBM only vs LGBM+XGB Ensemble)
        hybrid = HybridFreightRateModel(n_jobs=4).fit(tr_clean)
        base_log = hybrid.gam.predict_log(va)
        X_r = hybrid._prep_gbdt_frame(va)
        p4 = np.exp(base_log + hybrid.lgb_res.predict(X_r))
        p5 = hybrid.predict(va)

        preds = [
            ("Naive Trap LGBM (Raw + quote_signal)", p0),
            ("Clean Pure LightGBM", p1),
            ("Clean Pure XGBoost", p2),
            ("Spatial-Temporal GAM + Shrunk Lanes", p3),
            ("Hybrid GAM + LGBM Residual", p4),
            ("Final Hybrid GAM + LGBM/XGB Ensemble", p5),
        ]
        print(
            f"\n=== {fold['name']} | n_val={len(va):,} "
            f"(unseen={is_unseen.sum():,} [{is_unseen.mean()*100:.1f}%], qe={is_qe.sum():,}) ==="
        )
        for model_name, pred in preds:
            m_all = compute_metrics(y_va, pred)
            m_seen = compute_metrics(y_va[~is_unseen], pred[~is_unseen])
            m_unseen = compute_metrics(y_va[is_unseen], pred[is_unseen])
            m_qe = compute_metrics(y_va[is_qe], pred[is_qe])
            rows.append(
                {
                    "fold": fold["name"],
                    "model": model_name,
                    "RMSE": m_all["RMSE"],
                    "MAE": m_all["MAE"],
                    "MAPE%": m_all["MAPE%"],
                    "MdAPE%": m_all["MdAPE%"],
                    "R2": m_all["R2"],
                    "Seen_MAPE%": m_seen["MAPE%"],
                    "Unseen_MAPE%": m_unseen["MAPE%"],
                    "QE_MAPE%": m_qe["MAPE%"],
                }
            )
            print(
                f"  {model_name:38s} | RMSE=${m_all['RMSE']:6.2f} MAE=${m_all['MAE']:5.2f} "
                f"MAPE={m_all['MAPE%']:5.3f}% R2={m_all['R2']:.5f} | "
                f"Seen={m_seen['MAPE%']:5.3f}% Unseen={m_unseen['MAPE%']:5.3f}% QE={m_qe['MAPE%']:5.3f}%"
            )

    res_df = pd.DataFrame(rows)
    summary = (
        res_df.groupby("model", sort=False)[
            ["RMSE", "MAE", "MAPE%", "MdAPE%", "R2", "Seen_MAPE%", "Unseen_MAPE%", "QE_MAPE%"]
        ]
        .mean()
        .reset_index()
    )
    print("\n================ 3-FOLD SPATIO-TEMPORAL CV SUMMARY ================")
    print(summary.to_string(index=False))

    if save_results_csv is not None:
        save_results_csv.parent.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(save_results_csv, index=False)

    if save_chart is not None:
        save_chart.parent.mkdir(parents=True, exist_ok=True)
        _plot_benchmark_chart(summary, save_chart)

    return summary


def _plot_benchmark_chart(summary: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=180)
    models = summary["model"].tolist()
    short_labels = [
        "Naive Trap\n(quote_signal)",
        "Clean Pure\nLightGBM",
        "Clean Pure\nXGBoost",
        "Spatial-Temp\nGAM + Lanes",
        "Hybrid GAM\n+ LGBM",
        "Final Hybrid\nEnsemble",
    ]
    y_pos = np.arange(len(models))
    colors = ["#C0392B", "#6C8A91", "#859FA6", "#0D6E7A", "#095B66", "#064A56"]

    bars = ax1.barh(y_pos, summary["RMSE"], color=colors, height=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(short_labels, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("3-Fold Mean Validation RMSE ($)")
    ax1.set_title("Overall Spatio-Temporal RMSE ($)", loc="left", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="x", color="#D9E2E4", linewidth=0.8)
    ax1.spines[["top", "right"]].set_visible(False)
    for bar, val in zip(bars, summary["RMSE"]):
        ax1.text(val + 3.5, bar.get_y() + bar.get_height() / 2, f"${val:.2f}", va="center", fontsize=8.5, fontweight="bold")
    ax1.set_xlim(0, summary["RMSE"].max() * 1.18)

    # Right panel: Slice comparison (Seen vs Unseen Cities vs Quarter-End) for clean models
    clean_s = summary.iloc[1:].reset_index(drop=True)
    clean_labels = short_labels[1:]
    x = np.arange(len(clean_s))
    w = 0.25
    ax2.bar(x - w, clean_s["Seen_MAPE%"], width=w, color="#064A56", label="Seen Cities")
    ax2.bar(x, clean_s["Unseen_MAPE%"], width=w, color="#D95F43", label="Unseen Cold-Start Cities")
    ax2.bar(x + w, clean_s["QE_MAPE%"], width=w, color="#E0A43B", label="Quarter-End Months")
    ax2.set_xticks(x)
    ax2.set_xticklabels(clean_labels, fontsize=8.2)
    ax2.set_ylabel("Mean Absolute Percentage Error (%)")
    ax2.set_title("Generalization Across Key Slices (Clean Models)", loc="left", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", color="#D9E2E4", linewidth=0.8)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_spatiotemporal_cv()
