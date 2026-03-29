"""
Real-World Project: Weather Temperature Forecasting
=====================================================
Demonstrates multivariate time series forecasting:
- Temperature as target
- Humidity, pressure as exogenous features
- SARIMAX (exogenous classical model)
- LSTM (multivariate deep learning)
- Visualization and evaluation

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. DATA GENERATION (simulating Jena Climate dataset structure)
# ─────────────────────────────────────────────

def generate_climate_data(n_days: int = 730, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic daily climate data with:
    - Temperature (°C): target variable
    - Humidity (%): exogenous
    - Pressure (hPa): exogenous
    - Wind speed (m/s): exogenous
    """
    np.random.seed(seed)
    dates = pd.date_range("2021-01-01", periods=n_days, freq="D")
    t = np.arange(n_days)

    # Temperature: trend + annual cycle + noise
    temp_mean  = 12 + 0.001 * t                           # slight warming trend
    temp_cycle = 15 * np.sin(2 * np.pi * t / 365.25 - np.pi / 2)  # peak in summer
    temp_noise = np.random.normal(0, 2.5, n_days)
    temperature = temp_mean + temp_cycle + temp_noise

    # Humidity: anti-correlated with temperature
    hum_base  = 65 - 0.3 * temp_cycle
    humidity  = hum_base + np.random.normal(0, 8, n_days)
    humidity  = np.clip(humidity, 10, 100)

    # Pressure: mean-reverting, slight anti-correlation with temp
    pressure  = 1013 - 0.2 * temp_cycle + np.random.normal(0, 5, n_days)

    # Wind
    wind      = np.abs(3 + 2 * np.sin(2 * np.pi * t / 365.25) + np.random.normal(0, 1.5, n_days))

    return pd.DataFrame({
        "temperature": temperature.round(2),
        "humidity":    humidity.round(1),
        "pressure":    pressure.round(1),
        "wind_speed":  wind.round(2)
    }, index=dates)


# ─────────────────────────────────────────────
# 2. EDA VISUALIZATION
# ─────────────────────────────────────────────

def plot_climate_overview(df: pd.DataFrame) -> plt.Figure:
    """4-panel overview of climate variables."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    fig.suptitle("Climate Data Overview", fontsize=15, fontweight="bold")

    variables = [
        ("temperature", "Temperature (°C)", "#EF4444"),
        ("humidity",    "Humidity (%)",      "#3B82F6"),
        ("pressure",    "Pressure (hPa)",    "#10B981"),
        ("wind_speed",  "Wind Speed (m/s)",  "#F59E0B"),
    ]

    for ax, (col, label, color) in zip(axes, variables):
        ax.plot(df[col], color=color, linewidth=0.8, alpha=0.9)
        # Add 30-day rolling mean
        ax.plot(df[col].rolling(30).mean(), color="black", linewidth=1.5,
                linestyle="--", alpha=0.7, label="30-day MA")
        ax.set_ylabel(label, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].set_xlabel("Date")
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# 3. SARIMAX FORECAST
# ─────────────────────────────────────────────

def sarimax_temperature_forecast(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: str = "temperature",
    exog_cols: list = ["humidity", "pressure"]
) -> np.ndarray:
    """SARIMAX with humidity and pressure as exogenous variables."""
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        model = SARIMAX(
            train[target],
            exog=train[exog_cols],
            order=(1, 0, 1),
            seasonal_order=(1, 1, 0, 365 // 7),  # approx weekly seasonality
            enforce_stationarity=False
        ).fit(disp=False)

        forecast = model.forecast(len(test), exog=test[exog_cols])
        return forecast.values

    except Exception as e:
        print(f"⚠️ SARIMAX failed: {e} — falling back to naive seasonal")
        return train[target].iloc[-len(test):].values


# ─────────────────────────────────────────────
# 4. LSTM MULTIVARIATE FORECAST
# ─────────────────────────────────────────────

def lstm_multivariate_forecast(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str = "temperature",
    seq_len: int = 30
) -> np.ndarray:
    """Multivariate LSTM using all climate features."""
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Input, Dropout
        from tensorflow.keras.callbacks import EarlyStopping

        features = list(train_df.columns)

        scaler = MinMaxScaler()
        train_sc = scaler.fit_transform(train_df.values)
        test_sc  = scaler.transform(test_df.values)

        target_idx = features.index(target)

        def make_sequences(data, seq_len):
            X, y = [], []
            for i in range(len(data) - seq_len):
                X.append(data[i: i + seq_len])      # all features
                y.append(data[i + seq_len, target_idx])  # only target
            return np.array(X), np.array(y)

        X_tr, y_tr = make_sequences(train_sc, seq_len)
        X_te, y_te = make_sequences(
            np.vstack([train_sc[-seq_len:], test_sc]), seq_len
        )

        n_features = len(features)
        model = Sequential([
            Input(shape=(seq_len, n_features)),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(1)
        ])
        model.compile(optimizer="adam", loss="mse")
        model.fit(
            X_tr, y_tr,
            epochs=50, batch_size=32, validation_split=0.1,
            callbacks=[EarlyStopping(patience=10, restore_best_weights=True)],
            verbose=0
        )

        pred_sc = model.predict(X_te, verbose=0).flatten()

        # Inverse transform: need a full-feature array to invert scaler
        dummy = np.zeros((len(pred_sc), n_features))
        dummy[:, target_idx] = pred_sc
        inv = scaler.inverse_transform(dummy)
        return inv[:, target_idx]

    except ImportError:
        print("⚠️ TensorFlow not available — skipping LSTM forecast")
        return np.full(len(test_df), train_df[target].mean())


# ─────────────────────────────────────────────
# 5. MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  REAL-WORLD PROJECT: WEATHER TEMPERATURE FORECASTING")
    print("=" * 65)

    # Data
    df = generate_climate_data(n_days=730)
    TEST_DAYS = 60
    train_df = df.iloc[:-TEST_DAYS]
    test_df  = df.iloc[-TEST_DAYS:]
    print(f"\n📊 Data: {len(train_df)} train | {len(test_df)} test days")

    # EDA
    fig1 = plot_climate_overview(df)
    fig1.savefig("weather_overview.png", dpi=150, bbox_inches="tight")
    print("✅ Saved: weather_overview.png")

    # SARIMAX
    print("\n1️⃣  Running SARIMAX (temperature ~ humidity + pressure)...")
    sarimax_pred = sarimax_temperature_forecast(train_df, test_df)

    # LSTM multivariate
    print("\n2️⃣  Running Multivariate LSTM...")
    lstm_pred = lstm_multivariate_forecast(train_df, test_df)

    # Naive: same-day-last-year
    naive_pred = train_df["temperature"].iloc[-TEST_DAYS:].values

    y_test = test_df["temperature"].values
    predictions = {"SARIMAX": sarimax_pred, "LSTM (multivariate)": lstm_pred, "Naive (seasonal)": naive_pred}

    # Metrics
    print("\n📊 RESULTS:")
    print("─" * 50)
    for name, pred in predictions.items():
        mae  = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        print(f"  {name:<25}: MAE={mae:.4f} | RMSE={rmse:.4f}")

    # Forecast plot
    fig2, ax = plt.subplots(figsize=(14, 5))
    ax.plot(test_df.index, y_test, color="#1F2937", linewidth=2, label="Actual Temperature")
    colors = {"SARIMAX": "#2563EB", "LSTM (multivariate)": "#EF4444", "Naive (seasonal)": "#9CA3AF"}
    for name, pred in predictions.items():
        ax.plot(test_df.index, pred, color=colors[name], linewidth=1.5,
                linestyle="--", label=name, alpha=0.9)
    ax.set_title("Temperature Forecast — Model Comparison", fontsize=14, fontweight="bold")
    ax.set_ylabel("Temperature (°C)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig2.savefig("weather_forecast.png", dpi=150, bbox_inches="tight")
    print("\n✅ Saved: weather_forecast.png")
    print("=" * 65)


if __name__ == "__main__":
    main()
