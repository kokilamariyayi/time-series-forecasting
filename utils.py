"""
utils.py — Shared Utilities for Time Series Repository
========================================================
Reusable helpers used across multiple modules:
- Data loading (synthetic datasets)
- Train/val/test splitting
- Evaluation metrics (single source of truth)
- Plotting utilities
- Residual diagnostics

Import from any implementation:
    from utils import evaluate, train_test_split_ts, plot_forecast

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Tuple, Dict, Optional, List
import warnings
warnings.filterwarnings("ignore")


# ════════════════════════════════════════════════════════════
# 1. SYNTHETIC DATASETS
# ════════════════════════════════════════════════════════════

def make_trend_series(n: int = 200, slope: float = 1.0, noise: float = 5.0,
                       seed: int = 42) -> pd.Series:
    """Linear trend series."""
    np.random.seed(seed)
    t = np.arange(n)
    return pd.Series(100 + slope * t + np.random.normal(0, noise, n),
                     index=pd.date_range("2018-01", periods=n, freq="MS"),
                     name="trend_series")


def make_seasonal_series(n: int = 200, period: int = 12, amplitude: float = 30.0,
                          trend: float = 0.5, noise: float = 5.0, seed: int = 42) -> pd.Series:
    """Trend + seasonal series."""
    np.random.seed(seed)
    t = np.arange(n)
    values = (100 + trend * t
              + amplitude * np.sin(2 * np.pi * t / period)
              + np.random.normal(0, noise, n))
    return pd.Series(values, index=pd.date_range("2018-01", periods=n, freq="MS"),
                     name="seasonal_series")


def make_daily_series(n: int = 730, seed: int = 42) -> pd.Series:
    """Daily series with weekly + annual seasonality."""
    np.random.seed(seed)
    t = np.arange(n)
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    values = (200 + 0.1 * t
              + 15 * np.sin(2 * np.pi * t / 7)
              + 30 * np.sin(2 * np.pi * t / 365.25)
              + np.random.normal(0, 8, n))
    return pd.Series(np.maximum(values, 0), index=dates, name="daily_series")


def make_stationary_series(n: int = 300, ar: float = 0.6, seed: int = 42) -> pd.Series:
    """Stationary AR(1) series."""
    np.random.seed(seed)
    y = np.zeros(n)
    eps = np.random.normal(0, 1, n)
    for t in range(1, n):
        y[t] = ar * y[t-1] + eps[t]
    dates = pd.date_range("2018-01", periods=n, freq="MS")
    return pd.Series(y, index=dates, name="ar1_series")


# ════════════════════════════════════════════════════════════
# 2. TRAIN / VAL / TEST SPLITS
# ════════════════════════════════════════════════════════════

def train_test_split_ts(
    series: pd.Series,
    test_size: float = 0.2
) -> Tuple[pd.Series, pd.Series]:
    """
    Time-ordered train/test split (no shuffling!).

    Parameters
    ----------
    series    : full time series
    test_size : fraction for test set

    Returns
    -------
    (train, test)
    """
    n_test = int(len(series) * test_size)
    return series.iloc[:-n_test], series.iloc[-n_test:]


def train_val_test_split(
    series: pd.Series,
    val_size: float = 0.15,
    test_size: float = 0.15
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Three-way time-ordered split.

    Returns (train, val, test) — all in temporal order.
    """
    n = len(series)
    n_test = int(n * test_size)
    n_val  = int(n * val_size)
    n_tr   = n - n_val - n_test

    train = series.iloc[:n_tr]
    val   = series.iloc[n_tr: n_tr + n_val]
    test  = series.iloc[n_tr + n_val:]

    print(f"📊 Split: Train={len(train)} | Val={len(val)} | Test={len(test)}")
    return train, val, test


# ════════════════════════════════════════════════════════════
# 3. EVALUATION METRICS
# ════════════════════════════════════════════════════════════

def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))

def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))

def mape(actual: np.ndarray, predicted: np.ndarray, eps: float = 1e-8) -> float:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    return float(100 * np.mean(np.abs(a - p) / np.maximum(np.abs(a), eps)))

def smape(actual: np.ndarray, predicted: np.ndarray, eps: float = 1e-8) -> float:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    return float(100 * np.mean(2 * np.abs(a - p) / (np.abs(a) + np.abs(p) + eps)))

def mase(actual: np.ndarray, predicted: np.ndarray,
          train: np.ndarray, m: int = 1) -> float:
    naive_mae = np.mean(np.abs(np.asarray(train)[m:] - np.asarray(train)[:-m]))
    return mae(actual, predicted) / (naive_mae + 1e-10)

def r2(actual: np.ndarray, predicted: np.ndarray) -> float:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    ss_res = np.sum((a - p) ** 2)
    ss_tot = np.sum((a - np.mean(a)) ** 2)
    return float(1 - ss_res / (ss_tot + 1e-10))


def evaluate(
    actual: np.ndarray,
    predicted: np.ndarray,
    train: Optional[np.ndarray] = None,
    m: int = 1,
    label: str = "Model",
    verbose: bool = True
) -> Dict[str, float]:
    """
    Compute all metrics and optionally print them.

    Parameters
    ----------
    actual, predicted : arrays of same length
    train             : training series (for MASE)
    m                 : seasonal period (for MASE)
    label             : model name for display
    verbose           : print results

    Returns
    -------
    dict of metric names → values
    """
    metrics = {
        "MAE":      round(mae(actual,  predicted), 4),
        "RMSE":     round(rmse(actual, predicted), 4),
        "MAPE (%)": round(mape(actual, predicted), 4),
        "SMAPE (%)":round(smape(actual,predicted), 4),
        "R²":       round(r2(actual,   predicted), 4),
    }
    if train is not None:
        metrics["MASE"] = round(mase(actual, predicted, train, m), 4)

    if verbose:
        print(f"\n📊 {label}:")
        for k, v in metrics.items():
            print(f"   {k:<12}: {v}")

    return metrics


def compare_models(
    actual: np.ndarray,
    predictions: Dict[str, np.ndarray],
    train: Optional[np.ndarray] = None,
    m: int = 1
) -> pd.DataFrame:
    """
    Compare multiple models' metrics in a sorted DataFrame.

    Parameters
    ----------
    actual      : true test values
    predictions : {model_name: prediction_array}
    train, m    : for MASE

    Returns
    -------
    pd.DataFrame sorted by RMSE
    """
    rows = {}
    for name, pred in predictions.items():
        rows[name] = evaluate(actual, pred, train, m, label=name, verbose=False)

    df = pd.DataFrame(rows).T.sort_values("RMSE")
    print("\n📊 Model Comparison (sorted by RMSE):")
    print(df.to_string())
    return df


# ════════════════════════════════════════════════════════════
# 4. PLOTTING UTILITIES
# ════════════════════════════════════════════════════════════

def plot_series(
    series: pd.Series,
    title: str = "Time Series",
    color: str = "#2563EB",
    figsize: Tuple = (14, 4)
) -> plt.Figure:
    """Quick single-series plot."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(series, color=color, linewidth=1.2)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_train_test(
    train: pd.Series,
    test: pd.Series,
    title: str = "Train / Test Split",
    figsize: Tuple = (14, 4)
) -> plt.Figure:
    """Visualize train/test split."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(train, color="#2563EB", linewidth=1.2, label=f"Train ({len(train)} obs)")
    ax.plot(test,  color="#EF4444", linewidth=1.2, label=f"Test  ({len(test)} obs)")
    ax.axvline(test.index[0], color="black", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_forecast(
    train: pd.Series,
    test: pd.Series,
    forecast: pd.Series,
    lower_ci: Optional[pd.Series] = None,
    upper_ci: Optional[pd.Series] = None,
    model_name: str = "Model",
    n_history: int = 50,
    figsize: Tuple = (14, 5)
) -> plt.Figure:
    """Standard forecast plot with optional CI band."""
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(train.iloc[-n_history:], color="#9CA3AF", linewidth=1.2, label="Historical", alpha=0.8)
    ax.plot(test, color="#1F2937", linewidth=2, label="Actual", zorder=5)
    ax.plot(forecast, color="#2563EB", linewidth=2, linestyle="--", label=f"{model_name} Forecast")

    if lower_ci is not None and upper_ci is not None:
        ax.fill_between(forecast.index, lower_ci, upper_ci,
                         alpha=0.15, color="#2563EB", label="95% CI")

    ax.set_title(f"{model_name} — Forecast vs Actual", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_multi_forecast(
    actual: pd.Series,
    predictions: Dict[str, np.ndarray],
    train_tail: Optional[pd.Series] = None,
    title: str = "Model Comparison",
    figsize: Tuple = (14, 5)
) -> plt.Figure:
    """Overlay multiple model forecasts on the same plot."""
    colors = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#6366F1"]
    fig, ax = plt.subplots(figsize=figsize)

    if train_tail is not None:
        ax.plot(train_tail, color="#D1D5DB", linewidth=1, label="Historical", alpha=0.8)

    ax.plot(actual, color="#1F2937", linewidth=2, label="Actual", zorder=6)

    for (name, pred), color in zip(predictions.items(), colors):
        ax.plot(actual.index[:len(pred)], pred[:len(actual)],
                color=color, linewidth=1.5, linestyle="--", label=name, alpha=0.9)

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_residuals(
    actual: np.ndarray,
    predicted: np.ndarray,
    model_name: str = "Model",
    figsize: Tuple = (14, 8)
) -> plt.Figure:
    """Full 4-panel residual diagnostic."""
    from statsmodels.graphics.tsaplots import plot_acf
    from scipy import stats

    residuals = np.asarray(actual) - np.asarray(predicted)

    fig = plt.figure(figsize=figsize)
    fig.suptitle(f"{model_name} — Residual Diagnostics", fontsize=13, fontweight="bold")
    gs = gridspec.GridSpec(2, 2, hspace=0.4, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(residuals, color="#2563EB", linewidth=0.9)
    ax1.axhline(0, color="red", linestyle="--", linewidth=0.8)
    ax1.set_title("Residuals Over Time")
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[1, 0])
    plot_acf(residuals, ax=ax2, lags=min(30, len(residuals)//2 - 1),
             title="ACF of Residuals", color="#10B981")

    ax3 = fig.add_subplot(gs[1, 1])
    stats.probplot(residuals, plot=ax3)
    ax3.set_title("Q-Q Plot")

    for ax in [ax1, ax2, ax3]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════
# 5. QUICK SANITY CHECKS
# ════════════════════════════════════════════════════════════

def check_no_leakage(train: pd.Series, test: pd.Series) -> bool:
    """
    Verify train/test split has no temporal leakage.
    Raises ValueError if test data precedes train data.
    """
    if train.index.max() >= test.index.min():
        raise ValueError(
            f"⛔ DATA LEAKAGE DETECTED! "
            f"Train end ({train.index.max()}) >= Test start ({test.index.min()}). "
            f"Use time-ordered splitting."
        )
    print(f"✅ No leakage: train ends {train.index.max().date()} | test starts {test.index.min().date()}")
    return True


def check_stationarity_quick(series: pd.Series) -> bool:
    """Quick ADF test wrapper — True if stationary."""
    from statsmodels.tsa.stattools import adfuller
    p = adfuller(series.dropna())[1]
    status = p < 0.05
    label  = "✅ Stationary" if status else "❌ Non-stationary"
    print(f"{label} (ADF p={p:.4f})")
    return status
