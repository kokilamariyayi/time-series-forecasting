"""
Time Series Evaluation Metrics
================================
Comprehensive evaluation framework for time series forecasting models.

Metrics included:
- MAE  (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error)
- SMAPE (Symmetric MAPE)
- MASE (Mean Absolute Scaled Error)
- R²   (Coefficient of Determination)
- Theil's U statistic

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Dict, Optional, List
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. INDIVIDUAL METRICS
# ─────────────────────────────────────────────

def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Mean Absolute Error.

    MAE = (1/n) * Σ|y_i - ŷ_i|

    Properties:
    - Same unit as the series
    - Robust to outliers (vs MSE)
    - Does not penalize large errors heavily
    """
    return np.mean(np.abs(np.asarray(actual) - np.asarray(predicted)))


def mse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Mean Squared Error.

    MSE = (1/n) * Σ(y_i - ŷ_i)²

    Properties:
    - Penalizes large errors quadratically
    - Not in original units (use RMSE instead)
    """
    return np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Root Mean Squared Error.

    RMSE = √MSE

    Properties:
    - Same unit as series
    - Penalizes large errors more than MAE
    - Most common metric in time series
    """
    return np.sqrt(mse(actual, predicted))


def mape(actual: np.ndarray, predicted: np.ndarray, epsilon: float = 1e-8) -> float:
    """
    Mean Absolute Percentage Error.

    MAPE = (100/n) * Σ|y_i - ŷ_i| / max(|y_i|, ε)

    Properties:
    - Scale-independent (percentage)
    - Easy to interpret (e.g., "5% error")
    - Undefined when actual = 0
    - Asymmetric: penalizes under-forecasting more
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denom = np.maximum(np.abs(actual), epsilon)
    return 100 * np.mean(np.abs(actual - predicted) / denom)


def smape(actual: np.ndarray, predicted: np.ndarray, epsilon: float = 1e-8) -> float:
    """
    Symmetric Mean Absolute Percentage Error.

    SMAPE = (100/n) * Σ |y_i - ŷ_i| / ((|y_i| + |ŷ_i|) / 2 + ε)

    Properties:
    - Bounded between 0% and 200%
    - Symmetric treatment of over/under-forecast
    - More stable than MAPE near zero
    - Not truly symmetric (not recommended by some researchers)
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denom = (np.abs(actual) + np.abs(predicted)) / 2 + epsilon
    return 100 * np.mean(np.abs(actual - predicted) / denom)


def mase(
    actual: np.ndarray,
    predicted: np.ndarray,
    train: np.ndarray,
    seasonal_period: int = 1
) -> float:
    """
    Mean Absolute Scaled Error (Hyndman & Koehler, 2006).

    MASE = MAE / MAE_naive

    Where MAE_naive is the in-sample MAE of the seasonal naive forecast:
    naive_error = mean(|y_t - y_{t-m}|)  for t = m+1,...,n

    Properties:
    - Scale-independent
    - Symmetric
    - Defined even when actuals = 0
    - MASE < 1 means better than naive forecast
    - Recommended by Rob Hyndman
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    train = np.asarray(train, dtype=float)

    # Naive benchmark MAE
    naive_errors = np.abs(train[seasonal_period:] - train[:-seasonal_period])
    naive_mae = np.mean(naive_errors)

    if naive_mae == 0:
        return np.nan

    return mae(actual, predicted) / naive_mae


def r_squared(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Coefficient of Determination (R²).

    R² = 1 - SS_res / SS_tot

    Properties:
    - 1.0 = perfect fit
    - 0.0 = no better than mean prediction
    - Can be negative (worse than mean prediction)
    - Not ideal for time series (use with caution)
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot != 0 else 0.0


def theils_u(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Theil's U Statistic (U2 version).

    U = RMSE(model) / RMSE(naive)

    Where naive forecast = last observed value.

    Properties:
    - U < 1: model beats naive forecast
    - U = 1: model equivalent to naive
    - U > 1: naive is better
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    model_rmse = rmse(actual[1:], predicted[1:])
    naive_rmse = rmse(actual[1:], actual[:-1])  # naive = previous value

    return model_rmse / naive_rmse if naive_rmse != 0 else np.inf


# ─────────────────────────────────────────────
# 2. COMPREHENSIVE EVALUATION
# ─────────────────────────────────────────────

def evaluate(
    actual: np.ndarray,
    predicted: np.ndarray,
    train: Optional[np.ndarray] = None,
    seasonal_period: int = 1,
    model_name: str = "Model",
    verbose: bool = True
) -> Dict[str, float]:
    """
    Compute all evaluation metrics at once.

    Parameters
    ----------
    actual : array-like — true test values
    predicted : array-like — model forecasts
    train : array-like, optional — training series (for MASE)
    seasonal_period : int — for MASE computation
    model_name : str — label for display
    verbose : bool — print results

    Returns
    -------
    dict of all metrics
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):
        raise ValueError(
            f"Length mismatch: actual={len(actual)}, predicted={len(predicted)}"
        )

    metrics = {
        "MAE": round(mae(actual, predicted), 4),
        "RMSE": round(rmse(actual, predicted), 4),
        "MAPE (%)": round(mape(actual, predicted), 4),
        "SMAPE (%)": round(smape(actual, predicted), 4),
        "R²": round(r_squared(actual, predicted), 4),
        "Theil's U": round(theils_u(actual, predicted), 4),
    }

    if train is not None:
        metrics["MASE"] = round(mase(actual, predicted, train, seasonal_period), 4)

    if verbose:
        print(f"\n{'─' * 45}")
        print(f"  📊 EVALUATION: {model_name}")
        print(f"{'─' * 45}")
        for k, v in metrics.items():
            better = ""
            if k == "Theil's U":
                better = " ✅ Beats naive" if v < 1 else " ⚠️ Naive is better"
            elif k == "MASE" and not np.isnan(v):
                better = " ✅ Beats naive" if v < 1 else " ⚠️ Naive is better"
            print(f"  {k:<15}: {v}{better}")
        print(f"{'─' * 45}")

    return metrics


def compare_models(
    actual: np.ndarray,
    predictions: Dict[str, np.ndarray],
    train: Optional[np.ndarray] = None,
    seasonal_period: int = 1
) -> pd.DataFrame:
    """
    Compare multiple models side by side.

    Parameters
    ----------
    actual : true test values
    predictions : dict {model_name: predictions_array}
    train : training data (for MASE)
    seasonal_period : int

    Returns
    -------
    pd.DataFrame sorted by RMSE
    """
    results = {}
    for name, pred in predictions.items():
        results[name] = evaluate(actual, pred, train, seasonal_period, name, verbose=False)

    df = pd.DataFrame(results).T
    df = df.sort_values("RMSE")

    print("\n📊 MODEL COMPARISON (sorted by RMSE):")
    print(df.to_string())

    return df


# ─────────────────────────────────────────────
# 3. VISUALIZATION
# ─────────────────────────────────────────────

def plot_forecast_vs_actual(
    actual: np.ndarray,
    predictions: Dict[str, np.ndarray],
    title: str = "Forecast vs Actual",
    figsize: tuple = (14, 5)
):
    """Plot multiple model forecasts against actual values."""
    colors = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(actual, color="#1F2937", linewidth=2, label="Actual", zorder=5)

    for (name, pred), color in zip(predictions.items(), colors):
        ax.plot(pred, color=color, linewidth=1.5, linestyle="--", label=name, alpha=0.9)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_error_distribution(
    actual: np.ndarray,
    predicted: np.ndarray,
    model_name: str = "Model",
    figsize: tuple = (14, 5)
):
    """Plot residuals distribution and ACF."""
    residuals = np.asarray(actual) - np.asarray(predicted)

    fig, axes = plt.subplots(1, 3, figsize=figsize)
    fig.suptitle(f"{model_name} — Residual Analysis", fontsize=14, fontweight="bold")

    # 1. Residuals over time
    axes[0].plot(residuals, color="#2563EB", linewidth=1)
    axes[0].axhline(0, color="red", linestyle="--", linewidth=0.8)
    axes[0].set_title("Residuals Over Time")
    axes[0].grid(True, alpha=0.3)

    # 2. Histogram
    axes[1].hist(residuals, bins=30, color="#10B981", edgecolor="white", alpha=0.8)
    axes[1].set_title("Residuals Distribution")
    axes[1].grid(True, alpha=0.3)

    # 3. Q-Q plot
    from scipy import stats
    stats.probplot(residuals, plot=axes[2])
    axes[2].set_title("Q-Q Plot (Normality)")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig


def plot_metrics_radar(
    metrics_df: pd.DataFrame,
    normalize: bool = True,
    figsize: tuple = (8, 8)
):
    """
    Radar/spider chart comparing models across metrics.
    Lower values = better for all metrics.
    """
    # Select directional metrics (lower = better)
    metric_cols = [c for c in ["MAE", "RMSE", "MAPE (%)", "SMAPE (%)", "Theil's U"] if c in metrics_df.columns]
    df = metrics_df[metric_cols].copy()

    if normalize:
        df = (df - df.min()) / (df.max() - df.min() + 1e-8)

    n_metrics = len(metric_cols)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"polar": True})
    colors = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]

    for (model, row), color in zip(df.iterrows(), colors):
        values = row.values.tolist() + row.values[:1].tolist()
        ax.plot(angles, values, color=color, linewidth=2, label=model)
        ax.fill(angles, values, color=color, alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_cols, fontsize=10)
    ax.set_title("Model Comparison Radar Chart\n(Lower = Better)", fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# 4. MAIN DEMO
# ─────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  EVALUATION METRICS DEMO")
    print("=" * 55)

    np.random.seed(42)
    n = 100
    actual = 100 + 0.5 * np.arange(n) + np.random.normal(0, 5, n)
    train = actual[:70]
    test = actual[70:]

    # Simulate different model predictions
    predictions = {
        "ARIMA":  test + np.random.normal(0, 4, len(test)),
        "LSTM":   test + np.random.normal(0, 6, len(test)),
        "Naive":  np.full_like(test, train[-1]),
        "XGBoost": test + np.random.normal(0, 3, len(test))
    }

    # Compare models
    df = compare_models(test, predictions, train=train, seasonal_period=1)

    # Individual evaluation
    evaluate(test, predictions["ARIMA"], train=train, model_name="ARIMA")

    # Plots
    fig1 = plot_forecast_vs_actual(test, predictions)
    fig1.savefig("metrics_forecast_comparison.png", dpi=150, bbox_inches="tight")

    fig2 = plot_error_distribution(test, predictions["ARIMA"], "ARIMA")
    fig2.savefig("metrics_residuals.png", dpi=150, bbox_inches="tight")

    fig3 = plot_metrics_radar(df)
    fig3.savefig("metrics_radar.png", dpi=150, bbox_inches="tight")

    print("\n✅ Plots saved.")
    print("=" * 55)


if __name__ == "__main__":
    main()
