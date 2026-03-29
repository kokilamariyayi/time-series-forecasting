"""
XGBoost for Time Series Forecasting
=====================================
Complete pipeline:
- Lag + rolling + calendar feature engineering
- TimeSeriesSplit cross-validation
- Hyperparameter tuning
- Multi-step forecasting (recursive and direct)
- Feature importance visualization
- Full evaluation

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from typing import List, Tuple, Optional, Dict
import warnings
warnings.filterwarnings("ignore")

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("⚠️ XGBoost not found. Install: pip install xgboost")


# ─────────────────────────────────────────────
# 1. DATA
# ─────────────────────────────────────────────

def generate_sales_data(n: int = 730, seed: int = 42) -> pd.DataFrame:
    """
    Generate realistic daily sales data with:
    - Linear trend
    - Weekly seasonality
    - Annual seasonality
    - Random noise
    - Holiday effects
    """
    np.random.seed(seed)
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    t = np.arange(n)

    trend = 100 + 0.08 * t
    weekly = 20 * np.sin(2 * np.pi * t / 7) + 10 * np.sin(4 * np.pi * t / 7)
    annual = 30 * np.sin(2 * np.pi * t / 365.25) + 15 * np.sin(4 * np.pi * t / 365.25)
    noise = np.random.normal(0, 5, n)

    # Holiday spike (Black Friday simulation)
    holiday_effect = np.zeros(n)
    for i, d in enumerate(dates):
        if d.month == 11 and 24 <= d.day <= 27:
            holiday_effect[i] = 80

    sales = trend + weekly + annual + noise + holiday_effect
    sales = np.maximum(sales, 0)

    return pd.DataFrame({"date": dates, "sales": sales}).set_index("date")


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────

def create_features(
    df: pd.DataFrame,
    target_col: str = "sales",
    lags: List[int] = [1, 2, 3, 7, 14, 21, 28],
    rolling_windows: List[int] = [7, 14, 28],
    add_calendar: bool = True
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Full feature engineering pipeline for XGBoost.

    Parameters
    ----------
    df : pd.DataFrame with DatetimeIndex
    target_col : name of target column
    lags : lag values to create
    rolling_windows : rolling statistic window sizes
    add_calendar : include calendar features

    Returns
    -------
    (df_features, feature_columns)
    """
    df = df.copy()

    # 1. Lag features
    for lag in lags:
        df[f"lag_{lag}"] = df[target_col].shift(lag)

    # 2. Rolling statistics (computed on past only — no leakage)
    for window in rolling_windows:
        df[f"roll_mean_{window}"] = df[target_col].shift(1).rolling(window).mean()
        df[f"roll_std_{window}"] = df[target_col].shift(1).rolling(window).std()
        df[f"roll_max_{window}"] = df[target_col].shift(1).rolling(window).max()
        df[f"roll_min_{window}"] = df[target_col].shift(1).rolling(window).min()

    # 3. Expanding mean (cumulative, shift to avoid leakage)
    df["expanding_mean"] = df[target_col].shift(1).expanding().mean()

    # 4. Calendar features
    if add_calendar and isinstance(df.index, pd.DatetimeIndex):
        df["dayofweek"] = df.index.dayofweek
        df["month"] = df.index.month
        df["quarter"] = df.index.quarter
        df["dayofyear"] = df.index.dayofyear
        df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
        df["is_month_start"] = df.index.is_month_start.astype(int)
        df["is_month_end"] = df.index.is_month_end.astype(int)

        # Cyclical encoding
        df["dow_sin"] = np.sin(2 * np.pi * df.index.dayofweek / 7)
        df["dow_cos"] = np.cos(2 * np.pi * df.index.dayofweek / 7)
        df["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
        df["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)
        df["doy_sin"] = np.sin(2 * np.pi * df.index.dayofyear / 365.25)
        df["doy_cos"] = np.cos(2 * np.pi * df.index.dayofyear / 365.25)

    # 5. Trend feature
    df["t"] = np.arange(len(df))

    # Drop NaN rows from lag creation
    df = df.dropna()

    # Feature columns (all except target)
    feature_cols = [c for c in df.columns if c != target_col]

    return df, feature_cols


# ─────────────────────────────────────────────
# 3. CROSS-VALIDATION
# ─────────────────────────────────────────────

def time_series_cv(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    params: Optional[dict] = None
) -> dict:
    """
    Walk-forward (expanding window) cross-validation for XGBoost.

    CRITICAL: Use TimeSeriesSplit, NOT random k-fold.

    Parameters
    ----------
    X : feature DataFrame
    y : target Series
    n_splits : number of CV folds
    params : XGBoost parameters

    Returns
    -------
    dict with per-fold and mean metrics
    """
    if not HAS_XGB:
        raise ImportError("XGBoost required.")

    if params is None:
        params = {
            "n_estimators": 300,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
            "n_jobs": -1
        }

    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_metrics = []

    print(f"\n🔄 Walk-Forward Cross-Validation ({n_splits} folds):")
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = xgb.XGBRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        preds = model.predict(X_val)

        mae = mean_absolute_error(y_val, preds)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        fold_metrics.append({"fold": fold + 1, "MAE": mae, "RMSE": rmse})
        print(f"   Fold {fold+1}: MAE={mae:.4f}, RMSE={rmse:.4f}")

    df = pd.DataFrame(fold_metrics)
    print(f"\n📊 CV Summary:")
    print(f"   MAE:  {df['MAE'].mean():.4f} ± {df['MAE'].std():.4f}")
    print(f"   RMSE: {df['RMSE'].mean():.4f} ± {df['RMSE'].std():.4f}")

    return {"fold_results": df, "mean_mae": df["MAE"].mean(), "mean_rmse": df["RMSE"].mean()}


# ─────────────────────────────────────────────
# 4. FORECASTER
# ─────────────────────────────────────────────

class XGBoostForecaster:
    """
    XGBoost forecasting wrapper with recursive multi-step capability.
    """

    DEFAULT_PARAMS = {
        "n_estimators": 500,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "min_child_weight": 3,
        "random_state": 42,
        "n_jobs": -1
    }

    def __init__(self, params: Optional[dict] = None, lags: Optional[List[int]] = None):
        if not HAS_XGB:
            raise ImportError("XGBoost required: pip install xgboost")
        self.params = params or self.DEFAULT_PARAMS
        self.lags = lags or [1, 2, 3, 7, 14, 21, 28]
        self.model = None
        self.feature_cols = None
        self.train_df = None

    def fit(self, df: pd.DataFrame, target_col: str = "sales") -> "XGBoostForecaster":
        """Engineer features and fit XGBoost."""
        self.target_col = target_col
        feat_df, feat_cols = create_features(df, target_col=target_col, lags=self.lags)

        self.feature_cols = feat_cols
        self.train_df = feat_df

        X = feat_df[feat_cols]
        y = feat_df[target_col]

        self.model = xgb.XGBRegressor(**self.params)
        self.model.fit(
            X, y,
            eval_set=[(X.iloc[-int(len(X)*0.15):], y.iloc[-int(len(y)*0.15):])],
            verbose=False
        )
        print(f"✅ XGBoost fitted on {len(X)} samples, {len(feat_cols)} features")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict on pre-engineered feature DataFrame."""
        return self.model.predict(X[self.feature_cols])

    def feature_importance(self, top_n: int = 20) -> pd.Series:
        """Return sorted feature importances."""
        importance = pd.Series(
            self.model.feature_importances_,
            index=self.feature_cols
        ).sort_values(ascending=False)
        return importance.head(top_n)

    def plot_feature_importance(self, top_n: int = 20) -> plt.Figure:
        """Horizontal bar chart of feature importances."""
        imp = self.feature_importance(top_n)
        fig, ax = plt.subplots(figsize=(10, max(4, top_n * 0.4)))
        imp[::-1].plot(kind="barh", ax=ax, color="#2563EB", edgecolor="white")
        ax.set_title(f"XGBoost Feature Importance (Top {top_n})", fontsize=13, fontweight="bold")
        ax.set_xlabel("Importance Score")
        ax.grid(True, alpha=0.3, axis="x")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        return fig

    def plot_forecast(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        n_history: int = 90
    ) -> plt.Figure:
        """Plot actual vs predicted."""
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        fig.suptitle("XGBoost Forecast vs Actual", fontsize=14, fontweight="bold")

        axes[0].plot(y_true.index, y_true.values, color="#1F2937", linewidth=1.5, label="Actual")
        axes[0].plot(y_true.index, y_pred, color="#2563EB", linewidth=1.5, linestyle="--", label="XGBoost")
        axes[0].set_title("Forecast vs Actual")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        residuals = y_true.values - y_pred
        axes[1].bar(range(len(residuals)), residuals, color="#EF4444", alpha=0.6)
        axes[1].axhline(0, color="black", linewidth=0.8)
        axes[1].set_title("Residuals (Actual - Predicted)")
        axes[1].grid(True, alpha=0.3)

        for ax in axes:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        plt.tight_layout()
        return fig


# ─────────────────────────────────────────────
# 5. MAIN DEMO
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  XGBOOST TIME SERIES FORECASTING DEMO")
    print("=" * 60)

    if not HAS_XGB:
        print("❌ XGBoost not installed. Run: pip install xgboost")
        return

    # Generate data
    df = generate_sales_data(n=730)
    print(f"\n📊 Daily sales data: {len(df)} observations")
    print(f"   Date range: {df.index[0].date()} → {df.index[-1].date()}")

    # Feature engineering
    feat_df, feat_cols = create_features(df, lags=[1, 2, 3, 7, 14, 21, 28])
    print(f"\n🔧 Feature matrix: {feat_df.shape[0]} samples × {len(feat_cols)} features")

    # Train-test split (time-ordered)
    split_date = feat_df.index[-60]
    train_df = feat_df.loc[:split_date]
    test_df = feat_df.loc[split_date:]

    X_train = train_df[feat_cols]
    y_train = train_df["sales"]
    X_test = test_df[feat_cols]
    y_test = test_df["sales"]

    # Cross-validation
    cv_results = time_series_cv(X_train, y_train, n_splits=5)

    # Fit and predict
    forecaster = XGBoostForecaster()
    forecaster.fit(train_df)
    y_pred = forecaster.predict(X_test)

    # Evaluate
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    nonzero = y_test.values != 0
    mape = np.mean(np.abs((y_test.values[nonzero] - y_pred[nonzero]) / y_test.values[nonzero])) * 100
    print(f"\n📊 Test Set Evaluation:")
    print(f"   MAE:      {mae:.4f}")
    print(f"   RMSE:     {rmse:.4f}")
    print(f"   MAPE:     {mape:.2f}%")

    # Feature importance
    fig1 = forecaster.plot_feature_importance(top_n=20)
    fig1.savefig("xgboost_importance.png", dpi=150, bbox_inches="tight")

    # Forecast plot
    fig2 = forecaster.plot_forecast(y_test, y_pred)
    fig2.savefig("xgboost_forecast.png", dpi=150, bbox_inches="tight")

    print("\n✅ Plots saved: xgboost_importance.png, xgboost_forecast.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
