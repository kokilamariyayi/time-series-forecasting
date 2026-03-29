"""
Holt-Winters — Triple Exponential Smoothing
=============================================
Complete implementation with:
- Additive and Multiplicative variants
- Automatic parameter optimization
- Model comparison (additive vs multiplicative)
- Confidence interval approximation
- Multi-step forecasting

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error
from typing import Tuple, Optional, Literal
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. DATA
# ─────────────────────────────────────────────

def generate_seasonal_series(
    n: int = 120,
    trend: float = 2.0,
    seasonal_amplitude: float = 30.0,
    m: int = 12,
    multiplicative: bool = False,
    seed: int = 42
) -> pd.Series:
    """Generate series with trend and seasonality for Holt-Winters demo."""
    np.random.seed(seed)
    t = np.arange(n)
    dates = pd.date_range("2013-01", periods=n, freq="MS")

    level = 200 + trend * t
    season = seasonal_amplitude * np.sin(2 * np.pi * t / m)
    noise = np.random.normal(0, 5, n)

    if multiplicative:
        season_mult = 1 + (season / 200)
        values = level * season_mult + noise
    else:
        values = level + season + noise

    return pd.Series(np.maximum(values, 1), index=dates, name="seasonal_series")


# ─────────────────────────────────────────────
# 2. MODEL FITTING
# ─────────────────────────────────────────────

def fit_holtwinters(
    series: pd.Series,
    trend: Literal["add", "mul"] = "add",
    seasonal: Literal["add", "mul"] = "add",
    seasonal_periods: int = 12,
    damped_trend: bool = False
) -> ExponentialSmoothing:
    """
    Fit Holt-Winters model.

    Parameters
    ----------
    series : pd.Series
    trend : 'add' or 'mul'
    seasonal : 'add' or 'mul'
    seasonal_periods : int — m value
    damped_trend : bool — dampen trend for longer horizons

    Returns
    -------
    Fitted ExponentialSmoothing result
    """
    if seasonal == "mul" and (series <= 0).any():
        raise ValueError(
            "Multiplicative seasonal model requires strictly positive values. "
            "Use additive instead, or add a constant offset."
        )

    model = ExponentialSmoothing(
        series,
        trend=trend,
        seasonal=seasonal,
        seasonal_periods=seasonal_periods,
        damped_trend=damped_trend
    )
    result = model.fit(optimized=True, remove_bias=True)

    print(f"✅ Holt-Winters fitted (trend={trend}, seasonal={seasonal}, m={seasonal_periods})")
    print(f"   α (level):    {result.params['smoothing_level']:.4f}")
    print(f"   β (trend):    {result.params.get('smoothing_trend', 'N/A')}")
    print(f"   γ (seasonal): {result.params.get('smoothing_seasonal', 'N/A')}")
    print(f"   AIC: {result.aic:.2f} | BIC: {result.bic:.2f}")

    return result


def auto_holtwinters(
    series: pd.Series,
    seasonal_periods: int = 12
) -> Tuple:
    """
    Automatically select between additive and multiplicative variants.

    Fits both and selects by AIC.

    Returns
    -------
    best_result, best_config
    """
    configs = [
        ("add", "add", False),
        ("add", "mul", False),
        ("mul", "mul", False),
        ("add", "add", True),
    ]

    best_result = None
    best_aic = np.inf
    best_config = None

    print("\n🔍 Auto-selecting Holt-Winters configuration...")
    for trend, seasonal, damped in configs:
        if seasonal == "mul" and (series <= 0).any():
            continue
        try:
            result = ExponentialSmoothing(
                series,
                trend=trend,
                seasonal=seasonal,
                seasonal_periods=seasonal_periods,
                damped_trend=damped
            ).fit(optimized=True, remove_bias=True)

            config_str = f"(trend={trend}, seasonal={seasonal}, damped={damped})"
            print(f"   {config_str}: AIC={result.aic:.2f}")

            if result.aic < best_aic:
                best_aic = result.aic
                best_result = result
                best_config = (trend, seasonal, damped)
        except Exception as e:
            pass

    print(f"\n✅ Best config: {best_config} (AIC={best_aic:.2f})")
    return best_result, best_config


# ─────────────────────────────────────────────
# 3. FORECASTING
# ─────────────────────────────────────────────

def forecast_holtwinters(
    result,
    steps: int = 12,
    series_std: Optional[float] = None
) -> pd.DataFrame:
    """
    Generate forecast with approximate confidence intervals.

    Note: statsmodels ExponentialSmoothing uses simulation-based or
    analytical CI; here we use 1.96*σ approximation.

    Parameters
    ----------
    result : fitted Holt-Winters result
    steps : forecast horizon
    series_std : estimate of residual std for CI width (optional)

    Returns
    -------
    pd.DataFrame with forecast, lower_ci, upper_ci
    """
    forecast = result.forecast(steps=steps)

    # Approximate CI using residual std
    if series_std is None:
        series_std = np.std(result.resid)

    # CI widens as sqrt(h) for h-step-ahead
    h = np.arange(1, steps + 1)
    margin = 1.96 * series_std * np.sqrt(h)

    return pd.DataFrame({
        "forecast": forecast,
        "lower_ci": forecast - margin,
        "upper_ci": forecast + margin
    })


# ─────────────────────────────────────────────
# 4. EVALUATION
# ─────────────────────────────────────────────

def evaluate_holtwinters(
    train: pd.Series,
    test: pd.Series,
    seasonal_periods: int = 12
) -> pd.DataFrame:
    """
    Compare Holt-Winters configurations on test data.

    Returns DataFrame with all configs and their metrics.
    """
    configs = [
        ("add", "add", False, "Add-Add"),
        ("add", "mul", False, "Add-Mul"),
        ("add", "add", True, "Add-Add-Damped"),
    ]
    if (train > 0).all():
        configs.append(("mul", "mul", False, "Mul-Mul"))

    results = []
    for trend, seasonal, damped, label in configs:
        try:
            fit = ExponentialSmoothing(
                train,
                trend=trend,
                seasonal=seasonal,
                seasonal_periods=seasonal_periods,
                damped_trend=damped
            ).fit(optimized=True, remove_bias=True)

            preds = fit.forecast(len(test))
            mae = mean_absolute_error(test, preds)
            rmse = np.sqrt(mean_squared_error(test, preds))
            nonzero = test.values != 0
            mape = np.mean(np.abs((test.values[nonzero] - preds.values[nonzero]) / test.values[nonzero])) * 100

            results.append({
                "Config": label,
                "AIC": round(fit.aic, 2),
                "MAE": round(mae, 4),
                "RMSE": round(rmse, 4),
                "MAPE (%)": round(mape, 4)
            })
        except Exception:
            pass

    df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    print("\n📊 Holt-Winters Configuration Comparison:")
    print(df.to_string(index=False))
    return df


# ─────────────────────────────────────────────
# 5. VISUALIZATION
# ─────────────────────────────────────────────

def plot_components(result, series: pd.Series, title: str = "Holt-Winters Components") -> plt.Figure:
    """Plot the fitted level, trend, and seasonal components."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 12))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    axes[0].plot(series, color="#1F2937", linewidth=1.5)
    axes[0].plot(result.fittedvalues, color="#2563EB", linewidth=1.5, linestyle="--")
    axes[0].set_title("Observed vs Fitted")
    axes[0].legend(["Observed", "Fitted"], fontsize=9)

    axes[1].plot(result.level, color="#10B981", linewidth=1.5)
    axes[1].set_title("Level (L_t)")

    if hasattr(result, "slope") and result.slope is not None:
        axes[2].plot(result.slope, color="#F59E0B", linewidth=1.5)
    axes[2].set_title("Trend/Slope (b_t)")

    if hasattr(result, "season") and result.season is not None:
        axes[3].plot(result.season, color="#EF4444", linewidth=1.5)
    axes[3].set_title("Seasonal Component (S_t)")
    axes[3].axhline(0, color="black", linestyle="--", linewidth=0.8)

    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig


def plot_forecast(
    train: pd.Series,
    test: pd.Series,
    forecast_df: pd.DataFrame,
    config_label: str = "Holt-Winters"
) -> plt.Figure:
    """Forecast plot with CI band."""
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(train.iloc[-48:], color="#6B7280", linewidth=1.5, label="Historical")
    ax.plot(test, color="#1F2937", linewidth=2, linestyle="-", label="Actual (Test)")
    ax.plot(forecast_df["forecast"], color="#2563EB", linewidth=2, linestyle="--", label=f"{config_label} Forecast")
    ax.fill_between(
        forecast_df.index,
        forecast_df["lower_ci"],
        forecast_df["upper_ci"],
        alpha=0.2, color="#2563EB", label="95% CI (approx)"
    )

    ax.set_title(f"{config_label} — Forecast vs Actual", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# 6. MAIN DEMO
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  HOLT-WINTERS FORECASTING DEMO")
    print("=" * 60)

    # Generate additive seasonal series
    series = generate_seasonal_series(n=120, trend=2.0, seasonal_amplitude=30, m=12)
    train, test = series.iloc[:-24], series.iloc[-24:]
    print(f"\n📊 Series: {len(train)} train | {len(test)} test | period=12")

    # Compare configurations
    eval_df = evaluate_holtwinters(train, test, seasonal_periods=12)

    # Auto-select best
    best_result, best_config = auto_holtwinters(train, seasonal_periods=12)

    # Forecast
    forecast_df = forecast_holtwinters(best_result, steps=len(test))

    # Component plot
    fig1 = plot_components(best_result, train, f"Holt-Winters Components (trend={best_config[0]}, seasonal={best_config[1]})")
    fig1.savefig("hw_components.png", dpi=150, bbox_inches="tight")

    # Forecast plot
    fig2 = plot_forecast(train, test, forecast_df, config_label=f"Holt-Winters {best_config}")
    fig2.savefig("hw_forecast.png", dpi=150, bbox_inches="tight")

    # Test evaluation
    mae = mean_absolute_error(test, forecast_df["forecast"])
    rmse = np.sqrt(mean_squared_error(test, forecast_df["forecast"]))
    print(f"\n📊 Best Config Test Evaluation:")
    print(f"   MAE:  {mae:.4f}")
    print(f"   RMSE: {rmse:.4f}")

    print("\n✅ Plots saved: hw_components.png, hw_forecast.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
