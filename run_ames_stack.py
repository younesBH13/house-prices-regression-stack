"""Kaggle House Prices (Ames Housing, 79 Messy Features): Domain Cleaning + 5-Fold OOF GBDT+Linear Stacking Regressor."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
CHARTS_DIR = BASE_DIR / "charts"
REPORTS_DIR = BASE_DIR / "reports"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "axes.labelcolor": "#1E293B",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0F172A",
    "font.family": "DejaVu Sans",
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
})

NONE_CAT_COLS = [
    "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "MasVnrType",
]

QUALITY_MAP = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}


def clean_and_engineer(raw: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, dict]:
    df = raw.copy()
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])

    y_raw = pd.to_numeric(df["SalePrice"]).to_numpy(dtype=np.float64)
    df = df.drop(columns=["SalePrice"])

    # Remove classic Ames extreme partial-sale outliers (GrLivArea > 4000 & SalePrice < 300000)
    keep_mask = ~((pd.to_numeric(df["GrLivArea"], errors="coerce") > 4000) & (y_raw < 300000))
    outliers_removed = int((~keep_mask).sum())
    df = df.loc[keep_mask].reset_index(drop=True)
    y_raw = y_raw[keep_mask]
    y_log = np.log1p(y_raw)

    missing_before = int(df.isna().sum().sum())

    for col in NONE_CAT_COLS:
        if col in df.columns:
            df[col] = df[col].astype("object").fillna("None")

    for col in ["GarageYrBlt", "GarageArea", "GarageCars", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath", "MasVnrArea"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    if "LotFrontage" in df.columns and "Neighborhood" in df.columns:
        df["LotFrontage"] = pd.to_numeric(df["LotFrontage"], errors="coerce")
        df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(lambda s: s.fillna(s.median()))

    # Ordinal quality encoding
    for col in ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC", "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]:
        if col in df.columns:
            df[f"{col}_ord"] = df[col].astype(str).map(QUALITY_MAP).fillna(0).astype(np.float32)

    # Domain engineering
    df["TotalSF"] = pd.to_numeric(df["TotalBsmtSF"], errors="coerce").fillna(0) + pd.to_numeric(df["1stFlrSF"], errors="coerce").fillna(0) + pd.to_numeric(df["2ndFlrSF"], errors="coerce").fillna(0)
    df["TotalBath"] = pd.to_numeric(df["FullBath"], errors="coerce").fillna(0) + 0.5 * pd.to_numeric(df["HalfBath"], errors="coerce").fillna(0) + pd.to_numeric(df["BsmtFullBath"], errors="coerce").fillna(0) + 0.5 * pd.to_numeric(df["BsmtHalfBath"], errors="coerce").fillna(0)
    df["HouseAge"] = pd.to_numeric(df["YrSold"], errors="coerce") - pd.to_numeric(df["YearBuilt"], errors="coerce")
    df["RemodAge"] = pd.to_numeric(df["YrSold"], errors="coerce") - pd.to_numeric(df["YearRemodAdd"], errors="coerce")
    df["TotalPorchSF"] = pd.to_numeric(df["OpenPorchSF"], errors="coerce").fillna(0) + pd.to_numeric(df["EnclosedPorch"], errors="coerce").fillna(0) + pd.to_numeric(df["3SsnPorch"], errors="coerce").fillna(0) + pd.to_numeric(df["ScreenPorch"], errors="coerce").fillna(0)
    df["OverallQual_x_TotalSF"] = pd.to_numeric(df["OverallQual"], errors="coerce").fillna(0) * np.log1p(df["TotalSF"].clip(lower=0))

    audit = {
        "raw_rows": int(len(raw)),
        "cleaned_rows": int(len(df)),
        "outliers_removed": outliers_removed,
        "missing_cells_before": missing_before,
        "total_features_after_eng": int(df.shape[1]),
    }
    return df, y_log, audit


def main() -> None:
    raw = fetch_openml(name="house_prices", as_frame=True, parser="auto").frame.copy()
    X, y_log, audit = clean_and_engineer(raw)

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    for c in cat_cols:
        X[c] = X[c].astype(str)

    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
    ])

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    base_names = ["Ridge", "ElasticNet", "LightGBM", "XGBoost", "CatBoost"]
    oof_preds = {m: np.zeros(len(X), dtype=np.float64) for m in base_names}

    for fold, (tr_i, va_i) in enumerate(kf.split(X), 1):
        X_tr_raw, X_va_raw = X.iloc[tr_i], X.iloc[va_i]
        y_tr, y_va = y_log[tr_i], y_log[va_i]

        X_tr = pre.fit_transform(X_tr_raw)
        X_va = pre.transform(X_va_raw)

        models = {
            "Ridge": Ridge(alpha=14.0, random_state=42),
            "ElasticNet": ElasticNet(alpha=0.0006, l1_ratio=0.85, max_iter=5000, random_state=42),
            "LightGBM": LGBMRegressor(n_estimators=900, learning_rate=0.025, num_leaves=12, subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0, random_state=42, verbose=-1),
            "XGBoost": XGBRegressor(n_estimators=900, learning_rate=0.025, max_depth=3, subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0, random_state=42, n_jobs=-1),
            "CatBoost": CatBoostRegressor(iterations=1200, learning_rate=0.03, depth=5, l2_leaf_reg=4.0, random_seed=42, verbose=0),
        }
        for name, reg in models.items():
            reg.fit(X_tr, y_tr)
            oof_preds[name][va_i] = reg.predict(X_va)
        print(f"Completed Fold {fold}/5")

    # Meta-stacking Ridge over 5-Fold OOF predictions
    meta_X = np.column_stack([oof_preds[m] for m in base_names])
    meta_oof = np.zeros(len(X), dtype=np.float64)
    for tr_i, va_i in kf.split(meta_X):
        meta = Ridge(alpha=1.0)
        meta.fit(meta_X[tr_i], y_log[tr_i])
        meta_oof[va_i] = meta.predict(meta_X[va_i])
    oof_preds["Stacked Hybrid Ensemble"] = meta_oof

    metrics = {}
    y_usd = np.expm1(y_log)
    for name, pred_log in oof_preds.items():
        rmsle = float(np.sqrt(mean_squared_error(y_log, pred_log)))
        pred_usd = np.expm1(pred_log)
        mae_usd = float(mean_absolute_error(y_usd, pred_usd))
        r2 = float(r2_score(y_log, pred_log))
        metrics[name] = {"cv_rmsle": round(rmsle, 5), "cv_mae_usd": round(mae_usd, 0), "cv_r2_log": round(r2, 4)}

    # Chart: RMSLE Benchmark + Actual vs Predicted Price
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fig.suptitle("Kaggle House Prices (79 Messy Features) — 5-Fold OOF GBDT + Linear Stacking", fontsize=13.5, fontweight="bold", y=0.98)

    names = list(metrics.keys())
    rmsles = [metrics[n]["cv_rmsle"] for n in names]
    colors = ["#64748B", "#94A3B8", "#0EA5E9", "#3B82F6", "#8B5CF6", "#10B981"]
    bars = axes[0].barh(names, rmsles, color=colors)
    axes[0].set_xlim(0.09, max(rmsles) * 1.12)
    axes[0].set_title("5-Fold CV RMSLE (Lower = Better)")
    axes[0].set_xlabel("RMSLE (Root Mean Squared Log Error)")
    for b, v in zip(bars, rmsles):
        axes[0].text(v + 0.001, b.get_y() + b.get_height() / 2, f"{v:.5f}", va="center", fontsize=8.8, fontweight="bold")

    ens_usd = np.expm1(oof_preds["Stacked Hybrid Ensemble"])
    axes[1].scatter(y_usd / 1000, ens_usd / 1000, alpha=0.45, s=16, color="#10B981", edgecolors="none")
    lims = [30, 760]
    axes[1].plot(lims, lims, "k--", linewidth=1.2, alpha=0.7)
    axes[1].set_xlim(lims)
    axes[1].set_ylim(lims)
    axes[1].set_title(f"Actual vs Predicted SalePrice ($K)\n(Ensemble RMSLE: {metrics['Stacked Hybrid Ensemble']['cv_rmsle']:.5f} | MAE: ${metrics['Stacked Hybrid Ensemble']['cv_mae_usd']:,.0f})")
    axes[1].set_xlabel("Actual SalePrice ($K)")
    axes[1].set_ylabel("Predicted SalePrice ($K)")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(CHARTS_DIR / "01-House-Prices-Stacking-Benchmark.png", dpi=300)
    plt.close(fig)

    out = {"audit": audit, "models": metrics}
    (REPORTS_DIR / "house_prices_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
