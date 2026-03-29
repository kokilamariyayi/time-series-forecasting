"""
Exponential Smoothing: SES, DES (Holt's Method), Damped Trend
===============================================================
Implements and compares:
- Simple Exponential Smoothing (SES)     — level only
- Double Exponential Smoothing (Holt)    — level + trend
- Damped Trend Exponential Smoothing     — level + damped trend

Includes manual implementation for understanding + statsmodels version.

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error
from typing import Optional, Tuple, Dict
import warnings
warnings.filterwarnings("ignore")


# ════════════════════════════════════════════════════════════
# 1. MANUAL IMPLEMENTATIONS (for understanding)
# ════════════════════════════════════════════════════════════

def ses_manual(series: np.ndarray, alpha: float, l0: Optional[float] = None) -> np.ndarray:
    """
    Manual SES implementation for pedagogical clarity.

    L_t = α * Y_t + (1 - α) * L_{t-1}

    Parameters
    ----------
    series : array of observations
    alpha  : smoothing parameter ∈ (0, 1)
    l0     : initial level (None → use first observation)

    Returns
    -------
    np.ndarray of level estimates (same length as series)
    """
    n     = len(series)
    level = np.zeros(n)
    level[0] = series[0] if l0 is None else l0

    for t in range(1, n):
        level[t] = alpha * series[t] + (1 - alpha) * level[t - 1]

    return level


def holt_manual(
    series: np.ndarray,
    alpha: float,
    beta:  float,
    l0:    Optional[float] = None,
    b0:    Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Manual Holt's Double Exponential Smoothing.

    L_t = α * Y_t + (1 - α) * (L_{t-1} + b_{t-1})
    b_t = β * (L_t - L_{t-1}) + (1 - β) * b_{t-1}

    Parameters
    ----------
    series : array
    alpha  : level smoothing ∈ (0, 1)
    beta   : trend smoothing ∈ (0, 1)

    Returns
    -------
    (level, trend) arrays
    """
    n     = len(series)
    level = np.zeros(n)
    trend = np.zeros(n)

    level[0] = series[0]          if l0 is None else l0
    trend[0] = series[1] - series[0] if b0 is None else b0

    for t in range(1, n):
        level[t] = alpha * series[t] + (1 - alpha) * (level[t-1] + trend[t-1])
        trend[t] = beta  * (level[t] - level[t-1]) + (1 - beta) * trend[t-1]

    return level, trend


def holt_forecast_manual(level: np.ndarray, trend: np.ndarray, h: int) -> np.ndarray:
    """h-step-ahead forecast from Holt model: F_{T+h} = L_T + h * b_T."""
    L_T = level[-1]
    b_T = trend[-1]
    return np.array([L_T + h_i * b_T for h_i in range(1, h + 1)])


def damped_holt_manual(
    series: np.ndarray,
    alpha: float, beta: float, phi: float,
    l0: Optional[float] = None, b0: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Damped Trend Exponential Smoothing (Gardner & McKenzie, 1985).

    L_t = α * Y_t + (1 - α) * (L_{t-1} + φ * b_{t-1})
    b_t = β * (L_t - L_{t-1}) + (1 - β) * φ * b_{t-1}

    h-step forecast: F_{T+h} = L_T + (φ + φ² + ... + φ^h) * b_T

    φ < 1 dampens the trend for long horizons.
    φ = 1 → standard Holt.
    φ = 0 → SES (no trend).
    """
    n     = len(series)
    level = np.zeros(n)
    trend = np.zeros(n)

    level[0] = series[0]              if l0 is None else l0
    trend[0] = series[1] - series[0]  if b0 is None else b0

    for t in range(1, n):
        level[t] = alpha * series[t] + (1 - alpha) * (level[t-1] + phi * trend[t-1])
        trend[t] = beta  * (level[t] - level[t-1]) + (1 - beta) * phi * trend[t-1]

    return level, trend


def damped_forecast_manual(level: np.ndarray, trend: np.ndarray, phi: float, h: int) -> np.ndarray:
    """Damped trend h-step forecast."""
    L_T = level[-1]
    b_T = trend[-1]
    return np.array([L_T + sum(phi ** j for j in range(1, h_i + 1)) * b_T
                     for h_i in range(1, h + 1)])


# ════════════════════════════════════════════════════════════
# 2. STATSMODELS WRAPPERS (for production use)
# ════════════════════════════════════════════════════════════

def fit_ses(series: pd.Series) -> Tuple:
    """Fit SES using statsmodels (optimal α via MLE)."""
    model  = SimpleExpSmoothing(series, initialization_method="estimated")
    result = model.fit(optimized=True)
    alpha  = result.params["smoothing_level"]
    print(f"✅ SES fitted  — α={alpha:.4f}  |  AIC={result.aic:.2f}")
    return result, alpha


def fit_holt(series: pd.Series, damped: bool = False) -> Tuple:
    """Fit Holt's Double ES (with optional damping) via statsmodels."""
    model  = ExponentialSmoothing(series, trend="add", damped_trend=damped,
                                  initialization_method="estimated")
    result = model.fit(optimized=True)
    alpha  = result.params["smoothing_level"]
    beta   = result.params["smoothing_trend"]
    phi    = result.params.get("damping_trend", 1.0)
    label  = "Holt (Damped)" if damped else "Holt"
    print(f"✅ {label} fitted  — α={alpha:.4f}  β={beta:.4f}  φ={phi:.4f}  |  AIC={result.aic:.2f}")
    return result, (alpha, beta, phi)


# ════════════════════════════════════════════════════════════
# 3. PARAMETER SENSITIVITY ANALYSIS
# ════════════════════════════════════════════════════════════

def alpha_sensitivity(series: np.ndarray, alphas: list = [0.1, 0.3, 0.5, 0.7, 0.9]) -> plt.Figure:
    """
    Show how different α values affect SES smoothness.
    High α → follows data closely.
    Low  α → heavy smoothing / slow adaptation.
    """
    fig, ax = plt.subplots(figsize=(14, 5))
    colors  = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]
    x_axis  = np.arange(len(series))

    ax.plot(x_axis, series, color="#D1D5DB", linewidth=0.9, alpha=0.8, label="Original", zorder=1)
    for alpha, color in zip(alphas, colors):
        smoothed = ses_manual(series, alpha=alpha)
        ax.plot(x_axis, smoothed, color=color, linewidth=1.8,
                label=f"α = {alpha}", zorder=2)

    ax.set_title("SES: Effect of Smoothing Parameter α\n"
                  "(high α → tracks data; low α → heavy smoothing)",
                  fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════
# 4. COMPARISON & EVALUATION
# ════════════════════════════════════════════════════════════

def compare_es_methods(
    train: pd.Series,
    test:  pd.Series,
    h:     int
) -> pd.DataFrame:
    """
    Fit SES, Holt, Holt-Damped and compare on test set.
    """
    rows = []

    # SES
    ses_fit, _ = fit_ses(train)
    ses_fc     = ses_fit.forecast(h).values
    ses_mae    = mean_absolute_error(test.values[:h], ses_fc)
    ses_rmse   = np.sqrt(mean_squared_error(test.values[:h], ses_fc))
    rows.append({"Method": "SES", "MAE": round(ses_mae, 4), "RMSE": round(ses_rmse, 4)})

    # Holt
    holt_fit, _ = fit_holt(train, damped=False)
    holt_fc      = holt_fit.forecast(h).values
    holt_mae     = mean_absolute_error(test.values[:h], holt_fc)
    holt_rmse    = np.sqrt(mean_squared_error(test.values[:h], holt_fc))
    rows.append({"Method": "Holt", "MAE": round(holt_mae, 4), "RMSE": round(holt_rmse, 4)})

    # Holt Damped
    holt_d_fit, _ = fit_holt(train, damped=True)
    holt_d_fc      = holt_d_fit.forecast(h).values
    holt_d_mae     = mean_absolute_error(test.values[:h], holt_d_fc)
    holt_d_rmse    = np.sqrt(mean_squared_error(test.values[:h], holt_d_fc))
    rows.append({"Method": "Holt (Damped)", "MAE": round(holt_d_mae, 4), "RMSE": round(holt_d_rmse, 4)})

    df = pd.DataFrame(rows).sort_values("RMSE")
    print("\n📊 Exponential Smoothing Comparison:")
    print(df.to_string(index=False))
    return df, {"SES": ses_fc, "Holt": holt_fc, "Holt (Damped)": holt_d_fc}


# ════════════════════════════════════════════════════════════
# 5. VISUALIZATION
# ════════════════════════════════════════════════════════════

def plot_es_forecast(
    train: pd.Series,
    test:  pd.Series,
    forecasts: Dict[str, np.ndarray],
    title: str = "Exponential Smoothing Forecast Comparison"
) -> plt.Figure:
    """Plot all ES model forecasts vs actual."""
    colors = {"SES": "#2563EB", "Holt": "#10B981", "Holt (Damped)": "#F59E0B"}

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(train.iloc[-60:], color="#9CA3AF", linewidth=1.2, label="Train (last 60)")
    ax.plot(test, color="#1F2937", linewidth=2, label="Actual (Test)")

    for name, fc in forecasts.items():
        fc_index = test.index[:len(fc)]
        ax.plot(fc_index, fc[:len(fc_index)],
                color=colors.get(name, "#6366F1"), linewidth=1.8,
                linestyle="--", label=name)

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_long_horizon_comparison(train: pd.Series, horizon: int = 36) -> plt.Figure:
    """
    Demonstrate damped vs undamped Holt for long horizons.
    Damped trend is usually better for h > 6 steps.
    """
    holt_fit,   _ = fit_holt(train, damped=False)
    damped_fit, _ = fit_holt(train, damped=True)

    fc_holt   = holt_fit.forecast(horizon)
    fc_damped = damped_fit.forecast(horizon)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(train.iloc[-48:], color="#9CA3AF", linewidth=1.2, label="Historical")
    ax.plot(fc_holt,   color="#EF4444", linewidth=2, linestyle="--",
            label="Holt (undamped) — trend continues linearly")
    ax.plot(fc_damped, color="#2563EB", linewidth=2, linestyle="--",
            label="Holt (damped)   — trend flattens over time")

    ax.set_title(f"Long-Horizon Forecast ({horizon} steps): Damped vs Undamped Trend\n"
                  "(Damped trend is usually preferred for h > 6 steps)",
                  fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════
# 6. MAIN DEMO
# ════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  EXPONENTIAL SMOOTHING DEMO")
    print("=" * 60)

    np.random.seed(42)
    n      = 150
    dates  = pd.date_range("2019-01", periods=n, freq="MS")
    trend  = 100 + 1.5 * np.arange(n)
    noise  = np.random.normal(0, 8, n)
    series = pd.Series(trend + noise, index=dates, name="y")

    train, test = series.iloc[:-24], series.iloc[-24:]
    H = 24

    print(f"\n📊 Series: {len(train)} train | {len(test)} test | monthly, trend only")

    # Alpha sensitivity
    fig0 = alpha_sensitivity(series.values[:60], alphas=[0.1, 0.3, 0.5, 0.7, 0.95])
    fig0.savefig("es_alpha_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close(fig0)

    # Compare methods
    comp_df, forecasts = compare_es_methods(train, test, H)

    # Forecast comparison plot
    fig1 = plot_es_forecast(train, test, forecasts)
    fig1.savefig("es_forecast_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig1)

    # Long horizon: damped vs undamped
    fig2 = plot_long_horizon_comparison(train, horizon=48)
    fig2.savefig("es_long_horizon.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)

    print("\n✅ Plots saved:")
    print("   es_alpha_sensitivity.png")
    print("   es_forecast_comparison.png")
    print("   es_long_horizon.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
