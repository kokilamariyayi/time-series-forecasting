"""
Moving Average Smoothing Methods
==================================
Implements:
- Simple Moving Average (SMA)
- Weighted Moving Average (WMA)
- Exponential Moving Average (EMA)
- Cumulative Moving Average (CMA)
- Centered Moving Average (for decomposition)

Includes visualization, comparison, and forecasting baseline.

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Optional, List, Dict
import warnings
warnings.filterwarnings("ignore")


# ════════════════════════════════════════════════════════════
# 1. MOVING AVERAGE FUNCTIONS
# ════════════════════════════════════════════════════════════

def simple_moving_average(series: pd.Series, window: int) -> pd.Series:
    """
    Simple Moving Average (SMA).

    SMA_k(t) = (1/k) * Σ_{i=0}^{k-1} y_{t-i}

    All k observations receive equal weight 1/k.
    The first (k-1) values are NaN.
    """
    return series.rolling(window=window, min_periods=window).mean().rename(f"SMA_{window}")


def weighted_moving_average(series: pd.Series, window: int) -> pd.Series:
    """
    Weighted Moving Average (WMA).

    Weights: [1, 2, 3, ..., k] (normalized to sum to 1).
    More recent values receive higher weight.

    WMA_k(t) = Σ w_i * y_{t-i}  where w_i = (k-i) / Σ(k-i)
    """
    weights = np.arange(1, window + 1, dtype=float)
    weights /= weights.sum()

    def _wma(x):
        if len(x) < window:
            return np.nan
        return np.dot(x, weights)

    result = series.rolling(window=window).apply(_wma, raw=True)
    return result.rename(f"WMA_{window}")


def exponential_moving_average(series: pd.Series, span: int) -> pd.Series:
    """
    Exponential Moving Average (EMA) / Exponentially Weighted Mean.

    α = 2 / (span + 1)
    EMA(t) = α * y_t + (1-α) * EMA(t-1)

    EMA_k is NOT the same as SMA_k.
    EMA gives exponentially decaying weights: older obs → less weight.
    """
    return series.ewm(span=span, adjust=False).mean().rename(f"EMA_{span}")


def cumulative_moving_average(series: pd.Series) -> pd.Series:
    """
    Cumulative Moving Average (CMA).

    CMA(t) = (1/t) * Σ_{i=1}^{t} y_i

    Uses ALL available history up to t — no fixed window.
    """
    return series.expanding(min_periods=1).mean().rename("CMA")


def centered_moving_average(series: pd.Series, window: int) -> pd.Series:
    """
    Centered Moving Average (for seasonal decomposition).

    Uses symmetric window centered on t.
    For even window (e.g., 12): requires double-centering with 2×m.

    WARNING: Produces NaN at both ends. Cannot be used for forecasting.
    Only useful for decomposition (extracting trend component).
    """
    if window % 2 == 0:
        # Double-centered: average of two half-windows
        half = series.rolling(window=window, center=True).mean()
        result = half.rolling(window=2, center=True).mean()
    else:
        result = series.rolling(window=window, center=True).mean()

    return result.rename(f"CMA_centered_{window}")


# ════════════════════════════════════════════════════════════
# 2. OPTIMAL WINDOW SELECTION
# ════════════════════════════════════════════════════════════

def find_optimal_sma_window(
    train: pd.Series,
    val: pd.Series,
    windows: List[int] = [3, 5, 7, 10, 14, 21, 28]
) -> Dict:
    """
    Find optimal SMA window by minimizing validation MAE.

    Strategy: For each window k, use SMA_k as the 1-step-ahead forecast
    (i.e., forecast for t = last SMA value).

    Parameters
    ----------
    train, val : time-ordered train and validation series
    windows    : candidate window sizes

    Returns
    -------
    dict with best_window, all_results DataFrame
    """
    results = []
    combined = pd.concat([train, val])

    for w in windows:
        sma = simple_moving_average(combined, window=w)
        # 1-step-ahead: forecast for position i = SMA at position i-1
        forecast = sma.shift(1)
        forecast_val = forecast.iloc[len(train):]
        mae = np.mean(np.abs(val.values - forecast_val.values))
        results.append({"window": w, "MAE": round(mae, 4)})

    df = pd.DataFrame(results).sort_values("MAE")
    best = int(df.iloc[0]["window"])

    print(f"\n📊 SMA Window Selection (by val MAE):")
    print(df.to_string(index=False))
    print(f"\n✅ Best window: k = {best}")
    return {"best_window": best, "results": df}


# ════════════════════════════════════════════════════════════
# 3. FORECASTING WITH MOVING AVERAGES
# ════════════════════════════════════════════════════════════

def sma_forecast(series: pd.Series, window: int, steps: int = 1) -> np.ndarray:
    """
    Forecast using SMA: all h-step forecasts = last SMA value.

    This is the "flat" forecast: F_{t+h} = SMA_k(t) for all h ≥ 1.
    Suitable as a simple baseline, not for trending series.
    """
    last_sma = series.rolling(window=window).mean().iloc[-1]
    return np.full(steps, last_sma)


def ema_forecast(series: pd.Series, span: int, steps: int = 1) -> np.ndarray:
    """
    Forecast using EMA: F_{t+h} = EMA(t) for all h ≥ 1.

    Equivalent to SES (Simple Exponential Smoothing) with α = 2/(span+1).
    """
    last_ema = series.ewm(span=span, adjust=False).mean().iloc[-1]
    return np.full(steps, last_ema)


# ════════════════════════════════════════════════════════════
# 4. VISUALIZATION
# ════════════════════════════════════════════════════════════

def plot_ma_comparison(
    series: pd.Series,
    windows: List[int] = [7, 14, 30],
    include_ema: bool = True,
    n_last: int = 200,
    title: str = "Moving Average Comparison"
) -> plt.Figure:
    """
    Plot series with multiple MA overlays for visual comparison.
    """
    colors = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]
    series_plot = series.iloc[-n_last:]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(series_plot, color="#9CA3AF", linewidth=0.8, alpha=0.9, label="Original", zorder=1)

    for (w, color) in zip(windows, colors):
        sma = simple_moving_average(series, w).iloc[-n_last:]
        ax.plot(sma, color=color, linewidth=1.8, label=f"SMA({w})", zorder=2)

    if include_ema:
        ema = exponential_moving_average(series, span=windows[-1]).iloc[-n_last:]
        ax.plot(ema, color="#6366F1", linewidth=1.8, linestyle="--",
                label=f"EMA({windows[-1]})", zorder=3)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_ma_lag_effect(series: pd.Series, window: int = 20) -> plt.Figure:
    """Demonstrate the lag effect: SMA always trails the original."""
    fig, ax = plt.subplots(figsize=(14, 4))
    sma = simple_moving_average(series, window)

    ax.plot(series, color="#9CA3AF", linewidth=0.8, alpha=0.7, label="Original")
    ax.plot(sma, color="#EF4444", linewidth=2, label=f"SMA({window})  ← LAGS behind")

    # Annotate a peak
    peak_idx = series.idxmax()
    sma_peak = sma.idxmax()
    ax.axvline(peak_idx,  color="#2563EB", linestyle="--", linewidth=1, alpha=0.7)
    ax.axvline(sma_peak,  color="#EF4444", linestyle="--", linewidth=1, alpha=0.7)
    ax.annotate("True peak", xy=(peak_idx, series[peak_idx]),
                xytext=(10, 10), textcoords="offset points", fontsize=9, color="#2563EB")
    ax.annotate(f"SMA peak\n(lag)", xy=(sma_peak, sma[sma_peak]),
                xytext=(10, -20), textcoords="offset points", fontsize=9, color="#EF4444")

    ax.set_title(f"Lag Effect of SMA({window}): SMA always trails the original series",
                 fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_weight_comparison(window: int = 10) -> plt.Figure:
    """
    Visualize how SMA, WMA, and EMA weight past observations differently.
    """
    lags = np.arange(window)

    # SMA: equal weights
    sma_w = np.ones(window) / window

    # WMA: linearly increasing weights
    wma_w = np.arange(1, window + 1, dtype=float)
    wma_w /= wma_w.sum()
    wma_w = wma_w[::-1]  # most recent = highest

    # EMA: exponentially decaying weights
    alpha = 2 / (window + 1)
    ema_w = np.array([alpha * (1 - alpha) ** k for k in range(window)])
    ema_w /= ema_w.sum()

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(window)
    width = 0.25

    ax.bar(x - width, sma_w[::-1], width, color="#2563EB", alpha=0.8, label=f"SMA({window})")
    ax.bar(x,          wma_w[::-1], width, color="#10B981", alpha=0.8, label=f"WMA({window})")
    ax.bar(x + width, ema_w[::-1], width, color="#F59E0B", alpha=0.8, label=f"EMA(span={window})")

    ax.set_xlabel("Lag (0 = most recent)")
    ax.set_ylabel("Weight")
    ax.set_title(f"Weight Distribution: SMA vs WMA vs EMA  (k={window})",
                 fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════
# 5. MAIN DEMO
# ════════════════════════════════════════════════════════════

def main():
    print("=" * 55)
    print("  MOVING AVERAGE METHODS DEMO")
    print("=" * 55)

    # Data
    np.random.seed(42)
    n     = 300
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    t     = np.arange(n)
    trend   = 100 + 0.3 * t
    season  = 15 * np.sin(2 * np.pi * t / 30)
    noise   = np.random.normal(0, 6, n)
    series  = pd.Series(trend + season + noise, index=dates, name="sales")

    print(f"\n📊 Generated series: {n} observations")

    # Split for window selection
    train, val = series.iloc[:-30], series.iloc[-30:]

    # 1. Optimal window
    opt = find_optimal_sma_window(train, val, windows=[5, 7, 10, 14, 21, 28])

    # 2. Comparison plot
    fig1 = plot_ma_comparison(series, windows=[7, 14, 28], title="Sales — Moving Average Comparison")
    fig1.savefig("ma_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig1)

    # 3. Lag effect
    fig2 = plot_ma_lag_effect(series, window=20)
    fig2.savefig("ma_lag_effect.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)

    # 4. Weight comparison
    fig3 = plot_weight_comparison(window=10)
    fig3.savefig("ma_weights.png", dpi=150, bbox_inches="tight")
    plt.close(fig3)

    # 5. Baseline forecast comparison
    print("\n📊 Simple Baseline Forecasts (next 14 days):")
    for w in [7, 14, 28]:
        sma_f = sma_forecast(train, window=w, steps=14)
        ema_f = ema_forecast(train, span=w, steps=14)
        mae_sma = np.mean(np.abs(val.values[:14] - sma_f))
        mae_ema = np.mean(np.abs(val.values[:14] - ema_f))
        print(f"  window={w:2d}:  SMA-MAE={mae_sma:.4f}  |  EMA-MAE={mae_ema:.4f}")

    print("\n✅ Plots saved: ma_comparison.png, ma_lag_effect.png, ma_weights.png")
    print("=" * 55)


if __name__ == "__main__":
    main()
