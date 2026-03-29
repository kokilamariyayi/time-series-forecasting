"""
Linear Regression for Time Series Forecasting
===============================================
Demonstrates:
- Trend regression (linear, polynomial, log)
- Seasonal regression (dummies and Fourier terms)
- Ridge / Lasso regularization
- Residual analysis and Durbin-Watson test
- Combining trend + seasonality + residual (ARIMA) model

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from statsmodels.stats.stattools import durbin_watson
from typing import Tuple, List, Optional
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. DATA
# ─────────────────────────────────────────────

def generate_trend_seasonal_series(n: int = 200, seed: int = 42) -> pd.Series:
    """Series with linear trend, annual and semi-annual seasonality."""
    np.random.seed(seed)
    dates = pd.date_range("2017-01", periods=n, freq="MS")
    t = np.arange(n)

    trend   = 50 + 1.2 * t
    annual  = 30 * np.sin(2 * np.pi * t / 12) + 15 * np.cos(2 * np.pi * t / 12)
    semi    = 10 * np.sin(4 * np.pi * t / 12)
    noise   = np.random.normal(0, 6, n)

    return pd.Series(trend + annual + semi + noise, index=dates, name="y")


# ─────────────────────────────────────────────
# 2. FEATURE BUILDERS
# ─────────────────────────────────────────────

def build_trend_features(n: int, degree: int = 1) -> np.ndarray:
    """
    Build polynomial trend features.

    degree=1: [t]
    degree=2: [t, t²]
    degree=3: [t, t², t³]
    """
    t = np.arange(n).reshape(-1, 1)
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    return poly.fit_transform(t)


def build_fourier_features(n: int, period: int, K: int) -> np.ndarray:
    """
    Build K pairs of Fourier (sin/cos) features for a given period.

    Parameters
    ----------
    n      : series length
    period : seasonal period (e.g. 12 for monthly data)
    K      : number of Fourier harmonics (more = finer seasonality)

    Returns
    -------
    np.ndarray of shape (n, 2K)
    """
    t = np.arange(n)
    features = []
    for k in range(1, K + 1):
        features.append(np.sin(2 * np.pi * k * t / period))
        features.append(np.cos(2 * np.pi * k * t / period))
    return np.column_stack(features)


def build_seasonal_dummies(
    dates: pd.DatetimeIndex,
    freq: str = "monthly"
) -> pd.DataFrame:
    """
    Build seasonal dummy variables.

    freq='monthly': 11 dummies (M2..M12), M1 is reference
    freq='quarterly': 3 dummies
    freq='daily': 6 dummies (DOW 2..7)
    """
    if freq == "monthly":
        dummies = pd.get_dummies(dates.month, prefix="month", drop_first=True)
    elif freq == "quarterly":
        dummies = pd.get_dummies(dates.quarter, prefix="Q", drop_first=True)
    elif freq == "daily":
        dummies = pd.get_dummies(dates.dayofweek, prefix="dow", drop_first=True)
    else:
        raise ValueError(f"Unknown freq: {freq}")
    return dummies.astype(float)


def build_lag_features(series: pd.Series, lags: List[int]) -> pd.DataFrame:
    """Create lag feature DataFrame."""
    df = pd.DataFrame(index=series.index)
    for lag in lags:
        df[f"lag_{lag}"] = series.shift(lag)
    return df


# ─────────────────────────────────────────────
# 3. FULL FEATURE MATRIX
# ─────────────────────────────────────────────

def build_feature_matrix(
    series: pd.Series,
    trend_degree: int = 1,
    fourier_period: Optional[int] = 12,
    fourier_K: int = 3,
    use_dummies: bool = False,
    lags: Optional[List[int]] = None
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build the complete feature matrix for linear regression.

    Parameters
    ----------
    series         : target pd.Series with DatetimeIndex
    trend_degree   : polynomial trend degree (1=linear, 2=quadratic)
    fourier_period : period for Fourier terms (None to skip)
    fourier_K      : number of Fourier harmonics
    use_dummies    : add seasonal dummy variables
    lags           : list of lag values (None to skip)

    Returns
    -------
    (X_df, feature_names)
    """
    n = len(series)
    parts = {}

    # 1. Trend
    trend_feat = build_trend_features(n, degree=trend_degree)
    for i in range(trend_feat.shape[1]):
        parts[f"t^{i+1}"] = trend_feat[:, i]

    # 2. Fourier
    if fourier_period:
        fourier_feat = build_fourier_features(n, fourier_period, fourier_K)
        for k in range(fourier_K):
            parts[f"sin_{k+1}"] = fourier_feat[:, 2 * k]
            parts[f"cos_{k+1}"] = fourier_feat[:, 2 * k + 1]

    # 3. Seasonal dummies (optional, alternative to Fourier)
    if use_dummies and isinstance(series.index, pd.DatetimeIndex):
        dummies = build_seasonal_dummies(series.index)
        for col in dummies.columns:
            parts[col] = dummies[col].values

    # 4. Lag features (optional)
    if lags:
        lag_df = build_lag_features(series, lags)
        for col in lag_df.columns:
            parts[col] = lag_df[col].values

    X_df = pd.DataFrame(parts, index=series.index)
    X_df = X_df.dropna()  # drop NaN rows from lag creation
    feature_names = list(X_df.columns)

    return X_df, feature_names


# ─────────────────────────────────────────────
# 4. REGRESSION MODELS
# ─────────────────────────────────────────────

def fit_ols(X_train: np.ndarray, y_train: np.ndarray) -> LinearRegression:
    """Fit OLS linear regression."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def fit_ridge(X_train: np.ndarray, y_train: np.ndarray, alpha: float = 1.0) -> Ridge:
    """Fit Ridge (L2 regularized) regression."""
    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)
    return model


def fit_lasso(X_train: np.ndarray, y_train: np.ndarray, alpha: float = 0.1) -> Lasso:
    """Fit Lasso (L1 regularized) regression — performs feature selection."""
    model = Lasso(alpha=alpha, max_iter=5000)
    model.fit(X_train, y_train)
    zero_feats = np.sum(model.coef_ == 0)
    print(f"  Lasso zeroed out {zero_feats} features (implicit feature selection)")
    return model


def print_coefficients(model, feature_names: List[str], title: str = "Model Coefficients"):
    """Print named coefficients sorted by magnitude."""
    coefs = pd.Series(model.coef_, index=feature_names)
    coefs = coefs.sort_values(key=abs, ascending=False)
    print(f"\n📋 {title}:")
    print(f"   Intercept: {model.intercept_:.4f}")
    for name, val in coefs.items():
        print(f"   {name:<18}: {val:+.4f}")


# ─────────────────────────────────────────────
# 5. DIAGNOSTICS
# ─────────────────────────────────────────────

def residual_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    feature_names: List[str],
    title: str = "OLS Residuals"
) -> plt.Figure:
    """Residual analysis: time plot, histogram, ACF, DW test."""
    from statsmodels.graphics.tsaplots import plot_acf
    residuals = y_true - y_pred

    dw = durbin_watson(residuals)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"{title}  |  Durbin-Watson: {dw:.3f}", fontsize=13, fontweight="bold")

    axes[0].plot(residuals, color="#2563EB", linewidth=1)
    axes[0].axhline(0, color="red", linestyle="--", linewidth=0.8)
    axes[0].set_title("Residuals Over Time")
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(residuals, bins=25, color="#10B981", edgecolor="white", alpha=0.8)
    axes[1].set_title("Residuals Histogram")
    axes[1].grid(True, alpha=0.3)

    plot_acf(residuals, ax=axes[2], lags=30, title="ACF of Residuals", color="#F59E0B")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    if dw < 1.5:
        dw_interp = "⚠️ Positive autocorrelation in residuals"
    elif dw > 2.5:
        dw_interp = "⚠️ Negative autocorrelation in residuals"
    else:
        dw_interp = "✅ No significant autocorrelation (DW ≈ 2)"
    print(f"\n📋 Durbin-Watson = {dw:.3f}  →  {dw_interp}")

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# 6. MAIN DEMO
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  LINEAR REGRESSION FOR TIME SERIES DEMO")
    print("=" * 60)

    # Data
    series = generate_trend_seasonal_series(n=200)
    TEST_SIZE = 24
    train = series.iloc[:-TEST_SIZE]
    test  = series.iloc[-TEST_SIZE:]
    print(f"\n📊 Series: {len(train)} train | {len(test)} test | monthly frequency")

    # ── Model 1: Trend only ──
    X_all, feat_names = build_feature_matrix(series, trend_degree=1, fourier_period=None)
    X_train_t = X_all.iloc[:len(train)].values
    X_test_t  = X_all.iloc[len(train):].values

    scaler_t = StandardScaler()
    X_train_ts = scaler_t.fit_transform(X_train_t)
    X_test_ts  = scaler_t.transform(X_test_t)

    ols_trend = fit_ols(X_train_ts, train.values)
    pred_trend = ols_trend.predict(X_test_ts)
    rmse_trend = np.sqrt(mean_squared_error(test, pred_trend))
    print(f"\n  Trend-only RMSE: {rmse_trend:.4f}")

    # ── Model 2: Trend + Fourier ──
    X_all2, feat_names2 = build_feature_matrix(
        series, trend_degree=1, fourier_period=12, fourier_K=3
    )
    X_train_f = X_all2.iloc[:len(train)].values
    X_test_f  = X_all2.iloc[len(train):].values

    scaler_f = StandardScaler()
    X_train_fs = scaler_f.fit_transform(X_train_f)
    X_test_fs  = scaler_f.transform(X_test_f)

    ols_full = fit_ols(X_train_fs, train.values)
    pred_full = ols_full.predict(X_test_fs)
    rmse_full = np.sqrt(mean_squared_error(test, pred_full))
    print(f"  Trend+Fourier RMSE: {rmse_full:.4f}")

    print_coefficients(ols_full, feat_names2, "Trend + Fourier OLS")

    # ── Model 3: Ridge ──
    ridge = fit_ridge(X_train_fs, train.values, alpha=10.0)
    pred_ridge = ridge.predict(X_test_fs)
    rmse_ridge = np.sqrt(mean_squared_error(test, pred_ridge))
    print(f"  Ridge RMSE:        {rmse_ridge:.4f}")

    # ── Residual diagnostics ──
    fig_diag = residual_diagnostics(test.values, pred_full, feat_names2, "OLS (Trend + Fourier)")
    fig_diag.savefig("linreg_diagnostics.png", dpi=150, bbox_inches="tight")

    # ── Forecast plot ──
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(train.iloc[-48:], color="#6B7280", linewidth=1.2, label="Historical")
    ax.plot(test, color="#1F2937", linewidth=2, label="Actual (Test)")
    ax.plot(test.index, pred_trend, color="#EF4444", linewidth=1.5, linestyle="--", label="Trend Only")
    ax.plot(test.index, pred_full,  color="#2563EB", linewidth=1.8, linestyle="--", label="Trend + Fourier (OLS)")
    ax.plot(test.index, pred_ridge, color="#10B981", linewidth=1.5, linestyle=":", label="Ridge")
    ax.set_title("Linear Regression Variants — Forecast Comparison", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig("linreg_forecast.png", dpi=150, bbox_inches="tight")

    print("\n✅ Plots saved: linreg_diagnostics.png, linreg_forecast.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
