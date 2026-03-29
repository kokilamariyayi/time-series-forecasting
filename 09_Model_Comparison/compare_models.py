"""
Model Comparison: ARIMA vs XGBoost vs LSTM
============================================
Head-to-head benchmark across classical, ML, and DL approaches.

Compares:
- ARIMA (classical statistical)
- Holt-Winters Exponential Smoothing
- XGBoost (gradient boosting with lag features)
- LSTM (deep learning)

Evaluation on same dataset with same train/test split.

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings("ignore")

# Optional imports
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.callbacks import EarlyStopping
    HAS_TF = True
except ImportError:
    HAS_TF = False


# ─────────────────────────────────────────────
# 1. DATA
# ─────────────────────────────────────────────

def generate_benchmark_series(n: int = 300, seed: int = 42) -> pd.Series:
    """Generate a realistic series with trend, seasonality, and noise."""
    np.random.seed(seed)
    t = np.arange(n)
    trend = 0.3 * t
    season12 = 20 * np.sin(2 * np.pi * t / 12)
    season4 = 8 * np.sin(2 * np.pi * t / 4)
    noise = np.random.normal(0, 4, n)
    values = 200 + trend + season12 + season4 + noise
    dates = pd.date_range("2018-01", periods=n, freq="MS")
    return pd.Series(values, index=dates, name="benchmark_series")


# ─────────────────────────────────────────────
# 2. METRIC HELPERS
# ─────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae_ = mean_absolute_error(y_true, y_pred)
    rmse_ = np.sqrt(mean_squared_error(y_true, y_pred))
    nonzero = y_true != 0
    mape_ = np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100
    return {"MAE": round(mae_, 3), "RMSE": round(rmse_, 3), "MAPE (%)": round(mape_, 3)}


# ─────────────────────────────────────────────
# 3. INDIVIDUAL MODEL RUNNERS
# ─────────────────────────────────────────────

def run_arima(train: pd.Series, test: pd.Series) -> np.ndarray:
    """Fit ARIMA(1,1,1) and forecast."""
    if not HAS_STATSMODELS:
        print("⚠️ statsmodels not available — skipping ARIMA")
        return np.full(len(test), np.nan)
    try:
        model = ARIMA(train, order=(1, 1, 1)).fit()
        forecast = model.forecast(steps=len(test))
        return forecast.values
    except Exception as e:
        print(f"⚠️ ARIMA failed: {e}")
        return np.full(len(test), np.nan)


def run_holtwinters(train: pd.Series, test: pd.Series, seasonal_period: int = 12) -> np.ndarray:
    """Fit Holt-Winters additive model."""
    if not HAS_STATSMODELS:
        print("⚠️ statsmodels not available — skipping Holt-Winters")
        return np.full(len(test), np.nan)
    try:
        model = ExponentialSmoothing(
            train,
            trend="add",
            seasonal="add",
            seasonal_periods=seasonal_period
        ).fit(optimized=True)
        return model.forecast(len(test)).values
    except Exception as e:
        print(f"⚠️ Holt-Winters failed: {e}")
        return np.full(len(test), np.nan)


def run_naive(train: pd.Series, test: pd.Series, seasonal_period: int = 12) -> np.ndarray:
    """Seasonal naive: forecast = same period last season."""
    forecast = []
    train_vals = train.values
    for i in range(len(test)):
        idx = len(train_vals) - seasonal_period + (i % seasonal_period)
        if idx >= 0:
            forecast.append(train_vals[idx])
        else:
            forecast.append(train_vals[-1])
    return np.array(forecast)


def run_xgboost(train: pd.Series, test: pd.Series, lags: int = 24) -> np.ndarray:
    """XGBoost with lag features."""
    if not HAS_XGB:
        print("⚠️ xgboost not available — skipping XGBoost")
        return np.full(len(test), np.nan)

    full = pd.concat([train, test])

    def make_features(series: pd.Series, lags: int) -> pd.DataFrame:
        df = pd.DataFrame({"y": series})
        for lag in range(1, lags + 1):
            df[f"lag_{lag}"] = df["y"].shift(lag)
        df["month"] = series.index.month
        df["trend"] = np.arange(len(series))
        return df.dropna()

    full_df = make_features(full, lags)
    train_df = full_df.iloc[:len(train) - lags]
    test_df = full_df.iloc[len(train) - lags:]

    X_train = train_df.drop("y", axis=1)
    y_train = train_df["y"]
    X_test = test_df.drop("y", axis=1)

    model = xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train, verbose=False)
    return model.predict(X_test)


def run_lstm(train: pd.Series, test: pd.Series, seq_len: int = 24) -> np.ndarray:
    """Simple LSTM forecast."""
    if not HAS_TF:
        print("⚠️ TensorFlow not available — skipping LSTM")
        return np.full(len(test), np.nan)

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train.values.reshape(-1, 1)).flatten()
    all_scaled = scaler.transform(pd.concat([train, test]).values.reshape(-1, 1)).flatten()

    def make_sequences(data, seq_len):
        X, y = [], []
        for i in range(len(data) - seq_len):
            X.append(data[i:i + seq_len])
            y.append(data[i + seq_len])
        return np.array(X).reshape(-1, seq_len, 1), np.array(y)

    X_train, y_train = make_sequences(train_scaled, seq_len)

    model = Sequential([
        Input(shape=(seq_len, 1)),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(
        X_train, y_train,
        epochs=50, batch_size=16,
        validation_split=0.1,
        callbacks=[EarlyStopping(patience=10, restore_best_weights=True)],
        verbose=0
    )

    # Iterative forecast
    preds = []
    window = all_scaled[len(train) - seq_len:len(train)].tolist()
    for _ in range(len(test)):
        x = np.array(window[-seq_len:]).reshape(1, seq_len, 1)
        pred = model.predict(x, verbose=0)[0, 0]
        preds.append(pred)
        window.append(pred)

    preds_inv = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()
    return preds_inv


# ─────────────────────────────────────────────
# 4. BENCHMARK RUNNER
# ─────────────────────────────────────────────

def run_benchmark(
    series: pd.Series,
    test_size: float = 0.2,
    seasonal_period: int = 12
) -> Tuple:
    """Run all models and return comparison results."""
    n_test = int(len(series) * test_size)
    train = series.iloc[:-n_test]
    test = series.iloc[-n_test:]

    print(f"\n📊 Benchmark Setup:")
    print(f"   Train: {len(train)} obs | Test: {len(test)} obs")
    print(f"   Seasonal period: {seasonal_period}")

    results = {}

    print("\n1️⃣  Running Naive (Seasonal)...")
    results["Seasonal Naive"] = run_naive(train, test, seasonal_period)

    if HAS_STATSMODELS:
        print("2️⃣  Running ARIMA...")
        results["ARIMA(1,1,1)"] = run_arima(train, test)

        print("3️⃣  Running Holt-Winters...")
        results["Holt-Winters"] = run_holtwinters(train, test, seasonal_period)

    if HAS_XGB:
        print("4️⃣  Running XGBoost...")
        results["XGBoost"] = run_xgboost(train, test)

    if HAS_TF:
        print("5️⃣  Running LSTM...")
        results["LSTM"] = run_lstm(train, test)

    # Compute metrics
    metrics_rows = []
    for name, pred in results.items():
        if not np.all(np.isnan(pred)):
            m = compute_metrics(test.values, pred)
            m["Model"] = name
            metrics_rows.append(m)

    metrics_df = pd.DataFrame(metrics_rows).set_index("Model").sort_values("RMSE")

    return train, test, results, metrics_df


# ─────────────────────────────────────────────
# 5. VISUALIZATION
# ─────────────────────────────────────────────

def plot_comparison(
    train: pd.Series,
    test: pd.Series,
    results: dict,
    metrics_df: pd.DataFrame,
    figsize: Tuple = (16, 12)
):
    """Comprehensive comparison plot."""
    colors = {
        "Seasonal Naive": "#6B7280",
        "ARIMA(1,1,1)": "#2563EB",
        "Holt-Winters": "#10B981",
        "XGBoost": "#F59E0B",
        "LSTM": "#EF4444"
    }

    fig = plt.figure(figsize=figsize)
    fig.suptitle("Model Comparison: Time Series Forecasting Benchmark", fontsize=16, fontweight="bold")
    gs = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.35)

    # 1. Forecast comparison
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(train.iloc[-60:], color="#1F2937", linewidth=1.5, label="Train (last 60)", alpha=0.7)
    ax1.plot(test, color="#1F2937", linewidth=2, linestyle="-", label="Actual (Test)", zorder=5)
    for name, pred in results.items():
        if not np.all(np.isnan(pred)):
            color = colors.get(name, "#888")
            ax1.plot(test.index, pred, color=color, linewidth=1.5, linestyle="--", label=name, alpha=0.9)
    ax1.set_title("All Model Forecasts vs Actual", fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # 2. RMSE bar chart
    ax2 = fig.add_subplot(gs[1, 0])
    model_names = metrics_df.index.tolist()
    rmse_vals = metrics_df["RMSE"].values
    bar_colors = [colors.get(m, "#888") for m in model_names]
    bars = ax2.barh(model_names, rmse_vals, color=bar_colors, edgecolor="white")
    ax2.set_title("RMSE (lower = better)", fontweight="bold")
    ax2.grid(True, alpha=0.3, axis="x")
    for bar, val in zip(bars, rmse_vals):
        ax2.text(val + 0.1, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # 3. MAPE bar chart
    ax3 = fig.add_subplot(gs[1, 1])
    mape_vals = metrics_df["MAPE (%)"].values
    bars = ax3.barh(model_names, mape_vals, color=bar_colors, edgecolor="white")
    ax3.set_title("MAPE % (lower = better)", fontweight="bold")
    ax3.grid(True, alpha=0.3, axis="x")
    for bar, val in zip(bars, mape_vals):
        ax3.text(val + 0.05, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=9)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────

from typing import Tuple

def main():
    print("=" * 60)
    print("  MODEL COMPARISON BENCHMARK")
    print("=" * 60)

    series = generate_benchmark_series(n=300, seed=42)
    train, test, results, metrics_df = run_benchmark(series, test_size=0.2, seasonal_period=12)

    print("\n\n📊 FINAL RESULTS:")
    print("=" * 50)
    print(metrics_df.to_string())

    fig = plot_comparison(train, test, results, metrics_df)
    fig.savefig("model_comparison.png", dpi=150, bbox_inches="tight")
    print("\n✅ Saved: model_comparison.png")

    # Recommendations
    best = metrics_df["RMSE"].idxmin()
    print(f"\n🏆 Best model (RMSE): {best}")
    print("\n💡 When to use each model:")
    print("   • Naive       — Always use as baseline")
    print("   • ARIMA       — No/weak seasonality, interpretable, small data")
    print("   • Holt-Winters — Clear trend + seasonality, univariate")
    print("   • XGBoost     — Large data, many features, non-linear patterns")
    print("   • LSTM        — Very long sequences, complex nonlinearity")
    print("=" * 60)


if __name__ == "__main__":
    main()
