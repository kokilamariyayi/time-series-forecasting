"""
Stationarity Testing and Transformation
========================================
Test for stationarity and apply transformations to achieve it.

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf
from scipy import stats
from typing import Optional, Tuple
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. STATIONARITY TESTS
# ─────────────────────────────────────────────

def adf_test(series: pd.Series, alpha: float = 0.05, verbose: bool = True) -> dict:
    """
    Augmented Dickey-Fuller test for stationarity.

    H0: Unit root exists (non-stationary)
    H1: No unit root (stationary)

    Parameters
    ----------
    series : pd.Series
        Time series to test.
    alpha : float
        Significance level (default 0.05).
    verbose : bool
        Print formatted results.

    Returns
    -------
    dict with test statistic, p-value, critical values, and conclusion.
    """
    series = series.dropna()
    result = adfuller(series, autolag="AIC")

    output = {
        "test_statistic": round(result[0], 4),
        "p_value": round(result[1], 4),
        "n_lags": result[2],
        "n_observations": result[3],
        "critical_values": {k: round(v, 4) for k, v in result[4].items()},
        "stationary": result[1] < alpha
    }

    if verbose:
        print("─" * 50)
        print("  ADF TEST RESULTS")
        print("─" * 50)
        print(f"  Test Statistic : {output['test_statistic']}")
        print(f"  p-value        : {output['p_value']}")
        print(f"  # Lags Used    : {output['n_lags']}")
        print(f"  # Observations : {output['n_observations']}")
        for k, v in output["critical_values"].items():
            print(f"  Critical ({k}) : {v}")
        conclusion = "✅ STATIONARY" if output["stationary"] else "❌ NON-STATIONARY"
        print(f"\n  Conclusion: {conclusion}  (p < {alpha})")
        print("─" * 50)

    return output


def kpss_test(series: pd.Series, alpha: float = 0.05, verbose: bool = True) -> dict:
    """
    KPSS test for stationarity.

    H0: Series is stationary
    H1: Series is non-stationary

    Note: Opposite null hypothesis from ADF!
    """
    series = series.dropna()
    result = kpss(series, regression="c", nlags="auto")

    output = {
        "test_statistic": round(result[0], 4),
        "p_value": round(result[1], 4),
        "n_lags": result[2],
        "critical_values": {k: round(v, 4) for k, v in result[3].items()},
        "stationary": result[1] > alpha  # fail to reject H0 → stationary
    }

    if verbose:
        print("─" * 50)
        print("  KPSS TEST RESULTS")
        print("─" * 50)
        print(f"  Test Statistic : {output['test_statistic']}")
        print(f"  p-value        : {output['p_value']}")
        print(f"  # Lags Used    : {output['n_lags']}")
        for k, v in output["critical_values"].items():
            print(f"  Critical ({k}) : {v}")
        conclusion = "✅ STATIONARY" if output["stationary"] else "❌ NON-STATIONARY"
        print(f"\n  Conclusion: {conclusion}  (p > {alpha})")
        print("─" * 50)

    return output


def stationarity_report(series: pd.Series, alpha: float = 0.05) -> dict:
    """
    Run both ADF and KPSS tests and provide a combined diagnosis.
    
    Combined interpretation:
    ┌──────────────┬──────────────┬──────────────────────────────────┐
    │ ADF          │ KPSS         │ Conclusion                       │
    ├──────────────┼──────────────┼──────────────────────────────────┤
    │ Stationary   │ Stationary   │ Strongly stationary              │
    │ Stationary   │ Non-stat     │ Trend-stationary (remove trend)  │
    │ Non-stat     │ Stationary   │ Difference-stationary            │
    │ Non-stat     │ Non-stat     │ Non-stationary (needs fixing)    │
    └──────────────┴──────────────┴──────────────────────────────────┘
    """
    print("\n📋 STATIONARITY REPORT\n")
    adf = adf_test(series, alpha=alpha, verbose=True)
    print()
    kpss_r = kpss_test(series, alpha=alpha, verbose=True)

    adf_stat = adf["stationary"]
    kpss_stat = kpss_r["stationary"]

    if adf_stat and kpss_stat:
        diagnosis = "Strongly Stationary ✅"
        recommendation = "Series is ready for ARMA/ARIMA (d=0)."
    elif adf_stat and not kpss_stat:
        diagnosis = "Trend-Stationary ⚠️"
        recommendation = "Detrend the series (polynomial detrend or first difference)."
    elif not adf_stat and kpss_stat:
        diagnosis = "Difference-Stationary ⚠️"
        recommendation = "Apply first differencing (d=1 in ARIMA)."
    else:
        diagnosis = "Non-Stationary ❌"
        recommendation = "Apply differencing and/or log transform."

    print(f"\n📌 Diagnosis: {diagnosis}")
    print(f"💡 Recommendation: {recommendation}\n")

    return {"adf": adf, "kpss": kpss_r, "diagnosis": diagnosis}


# ─────────────────────────────────────────────
# 2. TRANSFORMATION FUNCTIONS
# ─────────────────────────────────────────────

def difference(series: pd.Series, order: int = 1, seasonal_period: Optional[int] = None) -> pd.Series:
    """
    Apply regular or seasonal differencing.

    Parameters
    ----------
    series : pd.Series
    order : int
        Number of regular differences.
    seasonal_period : int, optional
        If provided, apply seasonal differencing first.

    Returns
    -------
    pd.Series of differenced values.
    """
    result = series.copy()

    if seasonal_period:
        result = result.diff(seasonal_period).dropna()
        print(f"✅ Applied seasonal differencing (period={seasonal_period})")

    for i in range(order):
        result = result.diff(1).dropna()
        print(f"✅ Applied regular differencing (order {i+1})")

    return result


def log_transform(series: pd.Series, offset: float = 0.0) -> pd.Series:
    """Apply log transformation with optional offset for zero handling."""
    if (series + offset <= 0).any():
        raise ValueError(
            f"Series contains values <= {-offset}. Increase offset."
        )
    return np.log(series + offset)


def boxcox_transform(series: pd.Series) -> Tuple[pd.Series, float]:
    """
    Apply Box-Cox transformation (automatically finds optimal lambda).

    Returns (transformed_series, lambda_value)
    """
    if (series <= 0).any():
        raise ValueError("Box-Cox requires strictly positive values.")
    transformed, lam = stats.boxcox(series.values)
    result = pd.Series(transformed, index=series.index, name=f"BoxCox(λ={lam:.3f})")
    print(f"✅ Box-Cox applied with λ = {lam:.4f}")
    return result, lam


def inverse_boxcox(series: pd.Series, lam: float) -> pd.Series:
    """Reverse Box-Cox transformation for back-forecasting."""
    if abs(lam) < 1e-10:
        return np.exp(series)
    else:
        return np.power(np.abs(lam * series + 1), 1 / lam)


def find_differencing_order(series: pd.Series, max_d: int = 3, alpha: float = 0.05) -> int:
    """
    Automatically find the minimum differencing order to achieve stationarity.

    Returns
    -------
    int : differencing order d
    """
    temp = series.copy()
    for d in range(max_d + 1):
        result = adfuller(temp.dropna(), autolag="AIC")
        if result[1] < alpha:
            print(f"✅ Stationary at d={d} (p-value={result[1]:.4f})")
            return d
        if d < max_d:
            temp = temp.diff(1)
    print(f"⚠️ Series may require d>{max_d} or a non-linear transformation.")
    return max_d


# ─────────────────────────────────────────────
# 3. VISUALIZATION
# ─────────────────────────────────────────────

def plot_rolling_statistics(
    series: pd.Series,
    window: int = 12,
    title: str = "Rolling Mean & Standard Deviation",
    figsize: Tuple = (14, 5)
):
    """
    Plot original series with rolling mean and std to visually assess stationarity.
    """
    rolling_mean = series.rolling(window=window).mean()
    rolling_std = series.rolling(window=window).std()

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(series, color="#6B7280", linewidth=1.2, label="Original", alpha=0.8)
    ax.plot(rolling_mean, color="#2563EB", linewidth=2, label=f"Rolling Mean (w={window})")
    ax.plot(rolling_std, color="#EF4444", linewidth=2, linestyle="--", label=f"Rolling Std (w={window})")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_transformation_comparison(original: pd.Series, transformed: pd.Series, transform_name: str):
    """Plot before/after transformation side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    fig.suptitle(f"Transformation: {transform_name}", fontsize=14, fontweight="bold")

    axes[0].plot(original, color="#6B7280")
    axes[0].set_title("Original Series")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(transformed, color="#2563EB")
    axes[1].set_title(f"After {transform_name}")
    axes[1].grid(True, alpha=0.3)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# 4. MAIN DEMO
# ─────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  STATIONARITY ANALYSIS DEMO")
    print("=" * 55)

    # Non-stationary: AirPassengers (has trend + seasonality)
    np.random.seed(42)
    dates = pd.date_range("1949-01", periods=144, freq="MS")
    trend = np.linspace(100, 620, 144)
    season = 60 * np.sin(2 * np.pi * np.arange(144) / 12)
    noise = np.random.normal(0, 12, 144)
    passengers = pd.Series(trend + season + noise, index=dates, name="Passengers")

    # 1. Test original series
    print("\n📊 Testing ORIGINAL series:")
    stationarity_report(passengers)

    # 2. Find differencing order
    print("\n🔍 Finding required differencing order:")
    d = find_differencing_order(passengers)

    # 3. Apply log + first difference
    print("\n🔧 Applying log transform + first difference:")
    log_series = log_transform(passengers)
    diff_series = difference(log_series, order=1)

    print("\n📊 Testing TRANSFORMED series:")
    stationarity_report(diff_series)

    # 4. Visualizations
    fig1 = plot_rolling_statistics(passengers, title="Original — Rolling Statistics")
    fig1.savefig("stationarity_original.png", dpi=150, bbox_inches="tight")

    fig2 = plot_rolling_statistics(diff_series, title="After Log-Diff — Rolling Statistics")
    fig2.savefig("stationarity_transformed.png", dpi=150, bbox_inches="tight")

    fig3 = plot_transformation_comparison(passengers, diff_series, "Log + First Difference")
    fig3.savefig("stationarity_comparison.png", dpi=150, bbox_inches="tight")

    print("\n✅ Plots saved.")
    print("=" * 55)


if __name__ == "__main__":
    main()
