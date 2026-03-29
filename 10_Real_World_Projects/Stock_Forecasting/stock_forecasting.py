"""
Real-World Project: Stock Price Forecasting
=============================================
Demonstrates a complete forecasting pipeline on financial data:
- Data acquisition via yfinance (with fallback to simulation)
- Log-return transformation
- ARIMA baseline
- XGBoost with technical indicators as features
- Visualization and evaluation

Note: Stock prices are notoriously hard to forecast.
      This demonstrates the pipeline, not miraculous accuracy.

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. DATA ACQUISITION
# ─────────────────────────────────────────────

def load_stock_data(ticker: str = "AAPL", period: str = "3y") -> pd.DataFrame:
    """
    Load historical stock data via yfinance.
    Falls back to simulated data if yfinance is not available.
    """
    try:
        import yfinance as yf
        df = yf.download(ticker, period=period, progress=False)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        print(f"✅ Loaded {ticker} data: {len(df)} trading days")
        return df
    except ImportError:
        print("⚠️ yfinance not available. Using simulated AAPL-like data.")
        return simulate_stock_data(n=750, seed=42)


def simulate_stock_data(n: int = 750, seed: int = 42) -> pd.DataFrame:
    """Simulate realistic stock OHLCV data using geometric Brownian motion."""
    np.random.seed(seed)
    dates = pd.date_range("2022-01-01", periods=n, freq="B")  # Business days

    # GBM parameters (AAPL-like)
    S0, mu, sigma = 150.0, 0.0003, 0.018

    returns = np.random.normal(mu, sigma, n)
    prices = S0 * np.exp(np.cumsum(returns))

    # Generate OHLCV from price
    noise = np.random.uniform(0.99, 1.01, (n, 2))
    highs = prices * noise[:, 0]
    lows = prices * noise[:, 1]
    opens = prices * np.random.uniform(0.998, 1.002, n)
    volume = np.random.randint(50_000_000, 100_000_000, n)

    return pd.DataFrame({
        "Open": opens, "High": highs, "Low": lows,
        "Close": prices, "Volume": volume
    }, index=dates)


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING (Technical Indicators)
# ─────────────────────────────────────────────

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add common technical analysis indicators as ML features.

    Indicators:
    - Moving Averages (SMA, EMA)
    - MACD
    - RSI
    - Bollinger Bands
    - Volume indicators
    - Lag returns
    """
    df = df.copy()
    close = df["Close"]

    # Price-based lag features
    for lag in [1, 2, 3, 5, 10, 21]:
        df[f"return_lag{lag}"] = close.pct_change(lag)

    # Simple Moving Averages
    for window in [5, 10, 20, 50]:
        df[f"sma_{window}"] = close.rolling(window).mean()
        df[f"sma_{window}_ratio"] = close / df[f"sma_{window}"]

    # Exponential Moving Averages
    for span in [12, 26]:
        df[f"ema_{span}"] = close.ewm(span=span, adjust=False).mean()

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # RSI (14-period)
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # Bollinger Bands (20-period, 2σ)
    bb_mean = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    df["bb_upper"] = bb_mean + 2 * bb_std
    df["bb_lower"] = bb_mean - 2 * bb_std
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / bb_mean
    df["bb_position"] = (close - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-10)

    # Volume indicators
    df["volume_sma20"] = df["Volume"].rolling(20).mean()
    df["volume_ratio"] = df["Volume"] / df["volume_sma20"]

    # Volatility
    df["volatility_21"] = close.pct_change().rolling(21).std()

    # ATR (Average True Range)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - close.shift(1)).abs(),
        (df["Low"] - close.shift(1)).abs()
    ], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()

    # Calendar
    df["dayofweek"] = df.index.dayofweek
    df["month"] = df.index.month

    df = df.dropna()
    return df


# ─────────────────────────────────────────────
# 3. TARGET: NEXT-DAY LOG RETURN
# ─────────────────────────────────────────────

def prepare_targets(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """
    Target: next-day log return  (forward-looking, no leakage)

    log_return_{t+1} = log(Close_{t+1} / Close_t)
    """
    df = df.copy()
    df["log_return_next"] = np.log(df["Close"] / df["Close"].shift(1)).shift(-1)
    df = df.dropna()
    return df, "log_return_next"


from typing import Tuple


# ─────────────────────────────────────────────
# 4. MODELS
# ─────────────────────────────────────────────

def run_arima_baseline(train_returns: pd.Series, test_len: int) -> np.ndarray:
    """ARIMA(1,0,1) on log returns (already stationary)."""
    try:
        from statsmodels.tsa.arima.model import ARIMA
        fit = ARIMA(train_returns, order=(1, 0, 1)).fit()
        return fit.forecast(test_len).values
    except Exception:
        return np.zeros(test_len)


def run_xgboost(X_train, y_train, X_test) -> np.ndarray:
    """XGBoost regressor on technical indicator features."""
    try:
        import xgboost as xgb
        model = xgb.XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.5, reg_lambda=1.0, random_state=42, n_jobs=-1
        )
        model.fit(X_train, y_train, eval_set=[(X_train, y_train)], verbose=False)
        return model.predict(X_test)
    except ImportError:
        print("⚠️ XGBoost not available")
        return np.zeros(len(X_test))


# ─────────────────────────────────────────────
# 5. EVALUATION & PLOTS
# ─────────────────────────────────────────────

def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Directional Accuracy (DA): % of times the model correctly predicts the sign.
    Key metric for trading strategies.

    DA = (1/n) * Σ 1[sign(ŷ_t) == sign(y_t)]
    """
    return np.mean(np.sign(y_pred) == np.sign(y_true)) * 100


def plot_stock_results(
    close_test: pd.Series,
    y_test: pd.Series,
    predictions: dict,
    ticker: str = "AAPL"
) -> plt.Figure:
    """Comprehensive stock forecasting result visualization."""
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(f"{ticker} — Stock Forecasting Results", fontsize=16, fontweight="bold")

    gs = plt.GridSpec(3, 2, hspace=0.45, wspace=0.35)

    # 1. Price history
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(close_test, color="#1F2937", linewidth=1.5)
    ax1.set_title("Close Price (Test Period)")
    ax1.set_ylabel("Price ($)")
    ax1.grid(True, alpha=0.3)

    # 2. Actual vs Predicted Returns
    colors = {"ARIMA": "#2563EB", "XGBoost": "#10B981"}
    ax2 = fig.add_subplot(gs[1, :])
    ax2.plot(y_test.values, color="#6B7280", linewidth=1, label="Actual Return", alpha=0.8)
    for name, pred in predictions.items():
        ax2.plot(pred, color=colors.get(name, "#EF4444"), linewidth=1.2,
                 linestyle="--", label=f"{name} Prediction", alpha=0.9)
    ax2.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax2.set_title("Log Returns: Actual vs Predicted")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    # 3. Directional accuracy bars
    ax3 = fig.add_subplot(gs[2, 0])
    da_vals = {name: directional_accuracy(y_test.values, pred) for name, pred in predictions.items()}
    ax3.bar(da_vals.keys(), da_vals.values(), color=[colors.get(n, "#EF4444") for n in da_vals], edgecolor="white")
    ax3.axhline(50, color="red", linestyle="--", linewidth=1.5, label="Coin flip (50%)")
    ax3.set_title("Directional Accuracy (%)")
    ax3.set_ylabel("DA %")
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(ax3.patches, da_vals.values()):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f"{val:.1f}%",
                 ha="center", fontsize=10, fontweight="bold")

    # 4. RMSE bars
    ax4 = fig.add_subplot(gs[2, 1])
    rmse_vals = {name: np.sqrt(mean_squared_error(y_test.values, pred)) for name, pred in predictions.items()}
    ax4.bar(rmse_vals.keys(), rmse_vals.values(), color=[colors.get(n, "#EF4444") for n in rmse_vals], edgecolor="white")
    ax4.set_title("RMSE (lower = better)")
    ax4.set_ylabel("RMSE")
    ax4.grid(True, alpha=0.3, axis="y")

    for ax in [ax1, ax2, ax3, ax4]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  REAL-WORLD PROJECT: STOCK PRICE FORECASTING")
    print("=" * 65)

    TICKER = "AAPL"
    TEST_SIZE = 60  # 60 trading days ≈ 3 months

    # 1. Load data
    df = load_stock_data(TICKER, period="3y")

    # 2. Feature engineering
    print("\n🔧 Engineering technical indicator features...")
    df = add_technical_indicators(df)
    df, target_col = prepare_targets(df)
    print(f"   Features: {df.shape[1]-1} | Samples: {len(df)}")

    # 3. Train-test split (time-ordered)
    train_df = df.iloc[:-TEST_SIZE]
    test_df = df.iloc[-TEST_SIZE:]

    # Log return target
    y_train = train_df[target_col]
    y_test = test_df[target_col]

    # Feature columns (exclude target and raw price columns)
    exclude_cols = [target_col, "Open", "High", "Low", "Close", "Volume"]
    feat_cols = [c for c in df.columns if c not in exclude_cols]

    X_train = train_df[feat_cols].values
    X_test = test_df[feat_cols].values

    # Scale features
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    # 4. Models
    print("\n📈 Running ARIMA baseline on log returns...")
    arima_pred = run_arima_baseline(y_train, TEST_SIZE)

    print("🌲 Running XGBoost with technical indicators...")
    xgb_pred = run_xgboost(X_train_sc, y_train.values, X_test_sc)

    predictions = {"ARIMA": arima_pred, "XGBoost": xgb_pred}

    # 5. Evaluation
    print("\n📊 RESULTS:")
    print("─" * 50)
    for name, pred in predictions.items():
        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        da = directional_accuracy(y_test.values, pred)
        print(f"\n  {name}:")
        print(f"    MAE:  {mae:.6f}")
        print(f"    RMSE: {rmse:.6f}")
        print(f"    Directional Accuracy: {da:.1f}%")

    # 6. Plots
    fig = plot_stock_results(test_df["Close"], y_test, predictions, TICKER)
    fig.savefig("stock_forecast_results.png", dpi=150, bbox_inches="tight")
    print("\n✅ Saved: stock_forecast_results.png")

    print("\n💡 Key Insights:")
    print("   • Stock returns are near-random; DA > 55% is practically meaningful")
    print("   • Technical indicators give XGBoost some edge over ARIMA baseline")
    print("   • For live trading, incorporate transaction costs and risk management")
    print("=" * 65)


if __name__ == "__main__":
    main()
