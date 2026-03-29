"""
Random Forest for Time Series Forecasting
==========================================
Complete pipeline with:
- Feature engineering (lag, rolling, calendar)
- Walk-forward cross-validation
- Out-of-bag (OOB) evaluation
- Permutation feature importance
- Multi-step forecasting (direct strategy)
- Comparison with XGBoost

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from typing import List, Tuple, Optional, Dict
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. DATA
# ─────────────────────────────────────────────

def generate_nonlinear_series(n: int = 500, seed: int = 42) -> pd.Series:
    """
    Generate series with non-linear patterns ideal for tree-based models:
    - Multiplicative trend × seasonality
    - Threshold effects
    - Regime-switching noise
    """
    np.random.seed(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    t = np.arange(n)

    trend = 100 + 0.1 * t
    season = 20 * np.sin(2 * np.pi * t / 7) + 10 * np.sin(2 * np.pi * t / 365)

    # Non-linear: weekend spike
    dow = pd.DatetimeIndex(dates).dayofweek
    weekend_boost = np.where(dow >= 5, 30, 0)

    # Regime-switching noise (higher variance in summer)
    month = pd.DatetimeIndex(dates).month
    noise_std = np.where((month >= 6) & (month <= 8), 12, 5)
    noise = np.random.normal(0, noise_std, n)

    values = trend + season + weekend_boost + noise
    return pd.Series(np.maximum(values, 0), index=dates, name="nonlinear_series")


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────

def create_rf_features(
    series: pd.Series,
    lags: List[int] = [1, 2, 3, 7, 14, 21, 28],
    rolling_windows: List[int] = [7, 14, 28],
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Create feature matrix for Random Forest.

    Parameters
    ----------
    series : pd.Series with DatetimeIndex
    lags : list of lag values
    rolling_windows : list of window sizes

    Returns
    -------
    (feature_df, feature_column_names)
    """
    df = pd.DataFrame({"target": series})

    # Lag features (all shifted to avoid leakage)
    for lag in lags:
        df[f"lag_{lag}"] = series.shift(lag)

    # Rolling statistics (shift by 1 to avoid leakage)
    for w in rolling_windows:
        s = series.shift(1)
        df[f"roll_mean_{w}"] = s.rolling(w).mean()
        df[f"roll_std_{w}"]  = s.rolling(w).std()
        df[f"roll_max_{w}"]  = s.rolling(w).max()
        df[f"roll_min_{w}"]  = s.rolling(w).min()
        df[f"roll_skew_{w}"] = s.rolling(w).skew()

    # Calendar features (cyclical encoding)
    if isinstance(series.index, pd.DatetimeIndex):
        df["dayofweek"]  = series.index.dayofweek
        df["month"]      = series.index.month
        df["quarter"]    = series.index.quarter
        df["dayofyear"]  = series.index.dayofyear
        df["is_weekend"] = (series.index.dayofweek >= 5).astype(int)

        df["dow_sin"]   = np.sin(2 * np.pi * series.index.dayofweek / 7)
        df["dow_cos"]   = np.cos(2 * np.pi * series.index.dayofweek / 7)
        df["month_sin"] = np.sin(2 * np.pi * series.index.month / 12)
        df["month_cos"] = np.cos(2 * np.pi * series.index.month / 12)
        df["doy_sin"]   = np.sin(2 * np.pi * series.index.dayofyear / 365.25)
        df["doy_cos"]   = np.cos(2 * np.pi * series.index.dayofyear / 365.25)

    # Trend feature
    df["t"] = np.arange(len(series))

    df = df.dropna()
    feature_cols = [c for c in df.columns if c != "target"]
    return df, feature_cols


# ─────────────────────────────────────────────
# 3. WALK-FORWARD CROSS-VALIDATION
# ─────────────────────────────────────────────

def walk_forward_cv(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    rf_params: Optional[dict] = None
) -> pd.DataFrame:
    """
    Walk-forward (expanding window) cross-validation.

    Uses TimeSeriesSplit — each fold's validation set comes after training set.
    """
    if rf_params is None:
        rf_params = {
            "n_estimators": 200,
            "max_depth": None,
            "min_samples_leaf": 3,
            "max_features": "sqrt",
            "n_jobs": -1,
            "random_state": 42,
            "oob_score": True
        }

    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_results = []

    print(f"\n🔄 Walk-Forward CV ({n_splits} folds):")
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        rf = RandomForestRegressor(**rf_params)
        rf.fit(X_tr, y_tr)
        preds = rf.predict(X_val)

        mae  = mean_absolute_error(y_val, preds)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        fold_results.append({"fold": fold + 1, "MAE": mae, "RMSE": rmse,
                              "oob_score": rf.oob_score_ if rf_params.get("oob_score") else None})
        print(f"   Fold {fold+1}: MAE={mae:.4f} | RMSE={rmse:.4f}")

    df = pd.DataFrame(fold_results)
    print(f"\n📊 CV Summary → MAE: {df['MAE'].mean():.4f} ± {df['MAE'].std():.4f} | "
          f"RMSE: {df['RMSE'].mean():.4f} ± {df['RMSE'].std():.4f}")
    return df


# ─────────────────────────────────────────────
# 4. FORECASTER CLASS
# ─────────────────────────────────────────────

class RandomForestForecaster:
    """
    Random Forest time series forecaster with permutation importance.
    """

    DEFAULT_PARAMS = {
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "max_samples": 0.8,
        "oob_score": True,
        "n_jobs": -1,
        "random_state": 42
    }

    def __init__(
        self,
        params: Optional[dict] = None,
        lags: Optional[List[int]] = None
    ):
        self.params = params or self.DEFAULT_PARAMS
        self.lags = lags or [1, 2, 3, 7, 14, 21, 28]
        self.model = None
        self.feature_cols: List[str] = []
        self._feat_df: Optional[pd.DataFrame] = None

    def fit(self, series: pd.Series) -> "RandomForestForecaster":
        """Engineer features and fit the Random Forest."""
        self._feat_df, self.feature_cols = create_rf_features(series, lags=self.lags)

        X = self._feat_df[self.feature_cols]
        y = self._feat_df["target"]

        self.model = RandomForestRegressor(**self.params)
        self.model.fit(X, y)

        oob = f" | OOB R²={self.model.oob_score_:.4f}" if self.params.get("oob_score") else ""
        print(f"✅ RandomForest fitted — {len(X)} samples, {len(self.feature_cols)} features{oob}")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.feature_cols])

    def get_feature_importance(
        self,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        use_permutation: bool = False,
        top_n: int = 20
    ) -> pd.Series:
        """
        Get feature importances.

        Parameters
        ----------
        use_permutation : bool
            If True (and X_val/y_val provided), use permutation importance
            (more reliable than MDI for correlated features).
            If False, use mean decrease in impurity (MDI, fast but biased).
        """
        if use_permutation and X_val is not None and y_val is not None:
            result = permutation_importance(
                self.model, X_val[self.feature_cols], y_val,
                n_repeats=10, random_state=42, n_jobs=-1
            )
            imp = pd.Series(result.importances_mean, index=self.feature_cols)
        else:
            imp = pd.Series(self.model.feature_importances_, index=self.feature_cols)

        return imp.sort_values(ascending=False).head(top_n)

    def plot_feature_importance(
        self,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        use_permutation: bool = False,
        top_n: int = 20
    ) -> plt.Figure:
        imp = self.get_feature_importance(X_val, y_val, use_permutation, top_n)
        method = "Permutation" if use_permutation else "MDI"

        fig, ax = plt.subplots(figsize=(10, max(4, top_n * 0.4)))
        imp[::-1].plot(kind="barh", ax=ax, color="#10B981", edgecolor="white")
        ax.set_title(f"Random Forest Feature Importance — {method} (Top {top_n})",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("Importance")
        ax.grid(True, alpha=0.3, axis="x")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        return fig

    def plot_forecast(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        train_tail: Optional[pd.Series] = None
    ) -> plt.Figure:
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        fig.suptitle("Random Forest — Forecast vs Actual", fontsize=14, fontweight="bold")

        if train_tail is not None:
            axes[0].plot(train_tail, color="#6B7280", linewidth=1.2, label="Train (tail)", alpha=0.7)
        axes[0].plot(y_true, color="#1F2937", linewidth=1.8, label="Actual")
        axes[0].plot(y_true.index, y_pred, color="#10B981", linewidth=1.5,
                     linestyle="--", label="RF Forecast")
        axes[0].set_title("Forecast vs Actual")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        residuals = y_true.values - y_pred
        axes[1].bar(range(len(residuals)), residuals, color="#EF4444", alpha=0.6)
        axes[1].axhline(0, color="black", linewidth=0.8)
        axes[1].set_title("Residuals (Actual − Predicted)")
        axes[1].grid(True, alpha=0.3)

        for ax in axes:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        plt.tight_layout()
        return fig


# ─────────────────────────────────────────────
# 5. DIRECT MULTI-STEP FORECASTING
# ─────────────────────────────────────────────

def direct_multistep_forecast(
    series: pd.Series,
    horizon: int = 7,
    lags: Optional[List[int]] = None,
    rf_params: Optional[dict] = None
) -> np.ndarray:
    """
    Direct multi-step forecasting strategy.

    Train a separate model for each horizon h ∈ [1, ..., horizon].
    Model h predicts: y_{t+h} = f_h(y_{t-1}, y_{t-2}, ..., features_t)

    Avoids error accumulation (vs recursive strategy).
    Requires fitting 'horizon' separate models.

    Parameters
    ----------
    series : pd.Series
    horizon : int
    lags : lag values for features
    rf_params : RandomForestRegressor parameters

    Returns
    -------
    np.ndarray of shape (horizon,)
    """
    if lags is None:
        lags = [1, 2, 3, 7, 14]
    if rf_params is None:
        rf_params = {"n_estimators": 200, "random_state": 42, "n_jobs": -1}

    feat_df, feat_cols = create_rf_features(series, lags=lags)
    X = feat_df[feat_cols]

    predictions = []
    for h in range(1, horizon + 1):
        # Target shifted back by h (predicting h steps ahead)
        y_h = series.shift(-h).reindex(feat_df.index)
        mask = ~y_h.isna()

        X_train = X[mask]
        y_train = y_h[mask]

        if len(X_train) < 30:
            predictions.append(np.nan)
            continue

        rf = RandomForestRegressor(**rf_params)
        rf.fit(X_train, y_train)

        # Predict from the last available feature row
        last_features = X.iloc[[-1]]
        predictions.append(rf.predict(last_features)[0])

    return np.array(predictions)


# ─────────────────────────────────────────────
# 6. MAIN DEMO
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  RANDOM FOREST TIME SERIES FORECASTING DEMO")
    print("=" * 60)

    # Generate non-linear series
    series = generate_nonlinear_series(n=500)
    TEST_SIZE = 60

    print(f"\n📊 Series: {len(series)} obs | Test: {TEST_SIZE} days")

    # Feature engineering
    feat_df, feat_cols = create_rf_features(series)
    print(f"🔧 Features: {len(feat_cols)}")

    X = feat_df[feat_cols]
    y = feat_df["target"]

    # Time-ordered split
    X_train, X_test = X.iloc[:-TEST_SIZE], X.iloc[-TEST_SIZE:]
    y_train, y_test = y.iloc[:-TEST_SIZE], y.iloc[-TEST_SIZE:]
    train_tail = series.iloc[-(TEST_SIZE + 30):-TEST_SIZE]

    # Walk-forward CV
    cv_df = walk_forward_cv(X_train, y_train, n_splits=5)

    # Fit model
    forecaster = RandomForestForecaster()
    forecaster.fit(series.iloc[:-TEST_SIZE])

    y_pred = forecaster.predict(X_test)

    # Metrics
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mape = np.mean(np.abs((y_test.values - y_pred) / (y_test.values + 1e-8))) * 100
    print(f"\n📊 Test Evaluation:")
    print(f"   MAE:  {mae:.4f}")
    print(f"   RMSE: {rmse:.4f}")
    print(f"   MAPE: {mape:.2f}%")

    # Feature importance (MDI)
    fig1 = forecaster.plot_feature_importance(top_n=20, use_permutation=False)
    fig1.savefig("rf_feature_importance_mdi.png", dpi=150, bbox_inches="tight")

    # Permutation importance (more reliable)
    fig2 = forecaster.plot_feature_importance(X_test, y_test, use_permutation=True, top_n=20)
    fig2.savefig("rf_feature_importance_perm.png", dpi=150, bbox_inches="tight")

    # Forecast plot
    fig3 = forecaster.plot_forecast(y_test, y_pred, train_tail=train_tail)
    fig3.savefig("rf_forecast.png", dpi=150, bbox_inches="tight")

    # Direct multi-step forecast
    print("\n📅 Direct multi-step forecast (next 7 days):")
    ms_preds = direct_multistep_forecast(series, horizon=7)
    for h, p in enumerate(ms_preds, 1):
        print(f"   h={h}: {p:.2f}")

    print("\n✅ Plots saved: rf_feature_importance_mdi.png, rf_feature_importance_perm.png, rf_forecast.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
