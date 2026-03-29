"""
Real-World Project: Retail Sales Forecasting
==============================================
End-to-end forecasting pipeline for retail sales:
- Synthetic multi-product retail dataset
- Seasonality + promotions + trend
- SARIMA per-product baseline
- XGBoost with rich features
- Model comparison dashboard

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. DATA GENERATION
# ─────────────────────────────────────────────

def generate_retail_sales(
    n_weeks: int = 156,  # 3 years
    n_products: int = 3,
    seed: int = 42
) -> pd.DataFrame:
    """
    Generate realistic weekly retail sales with:
    - Linear trend
    - Weekly & annual seasonality
    - Holiday effects (Christmas, Black Friday)
    - Promotional events (random)
    - Product-specific patterns
    """
    np.random.seed(seed)
    dates = pd.date_range("2021-01-04", periods=n_weeks, freq="W-MON")

    products = {
        "Electronics": {"base": 500, "trend": 1.5, "seasonal_amp": 80, "noise_std": 30},
        "Clothing":    {"base": 300, "trend": 0.5, "seasonal_amp": 60, "noise_std": 20},
        "Grocery":     {"base": 800, "trend": 0.8, "seasonal_amp": 40, "noise_std": 25},
    }

    records = []
    t = np.arange(n_weeks)

    for prod_name, params in list(products.items())[:n_products]:
        base = params["base"]
        trend = params["trend"] * t
        # Annual seasonality (52-week)
        annual = params["seasonal_amp"] * np.sin(2 * np.pi * t / 52)
        # Christmas spike (last 2 weeks of Dec)
        xmas_effect = np.zeros(n_weeks)
        # Black Friday (3rd Friday of Nov ≈ week 46 of the year)
        bf_effect = np.zeros(n_weeks)

        for i, d in enumerate(dates):
            if d.month == 12 and d.day >= 15:
                xmas_effect[i] = base * 0.8
            if d.month == 11 and 20 <= d.day <= 27:
                bf_effect[i] = base * 0.5

        # Random promotions
        promo = np.zeros(n_weeks)
        promo_weeks = np.random.choice(n_weeks, size=n_weeks // 12, replace=False)
        promo[promo_weeks] = base * 0.2

        noise = np.random.normal(0, params["noise_std"], n_weeks)
        sales = base + trend + annual + xmas_effect + bf_effect + promo + noise
        sales = np.maximum(sales, 0)

        for i, (d, s) in enumerate(zip(dates, sales)):
            records.append({
                "date": d,
                "product": prod_name,
                "sales": round(s, 2),
                "is_promo": int(i in promo_weeks),
                "week_of_year": d.isocalendar()[1],
                "month": d.month,
                "quarter": d.quarter,
                "year": d.year
            })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────

def engineer_sales_features(
    df: pd.DataFrame,
    product: str,
    lags: list = [1, 2, 3, 4, 8, 13, 26, 52]
) -> pd.DataFrame:
    """Create features for a single product's sales."""
    pdf = df[df["product"] == product].copy().set_index("date").sort_index()

    target = pdf["sales"]

    # Lag features
    for lag in lags:
        pdf[f"lag_{lag}"] = target.shift(lag)

    # Rolling features (past-only, shifted by 1)
    for w in [4, 8, 13, 26]:
        pdf[f"roll_mean_{w}"] = target.shift(1).rolling(w).mean()
        pdf[f"roll_std_{w}"] = target.shift(1).rolling(w).std()

    # Cyclical encoding
    pdf["week_sin"] = np.sin(2 * np.pi * pdf.index.isocalendar().week / 52)
    pdf["week_cos"] = np.cos(2 * np.pi * pdf.index.isocalendar().week / 52)
    pdf["month_sin"] = np.sin(2 * np.pi * pdf.index.month / 12)
    pdf["month_cos"] = np.cos(2 * np.pi * pdf.index.month / 12)

    # Trend
    pdf["t"] = np.arange(len(pdf))

    return pdf.dropna()


# ─────────────────────────────────────────────
# 3. SARIMA FORECAST (BASELINE)
# ─────────────────────────────────────────────

def sarima_forecast(train: pd.Series, horizon: int) -> np.ndarray:
    """Fit SARIMA(1,1,1)(1,1,1)[52] and forecast."""
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 52))
        fit = model.fit(disp=False)
        return fit.forecast(horizon).values
    except Exception as e:
        print(f"⚠️ SARIMA failed: {e}")
        return np.full(horizon, train.mean())


# ─────────────────────────────────────────────
# 4. XGBOOST FORECAST
# ─────────────────────────────────────────────

def xgboost_forecast(feat_df: pd.DataFrame, horizon: int) -> np.ndarray:
    """XGBoost on engineered features."""
    try:
        import xgboost as xgb

        feat_cols = [c for c in feat_df.columns if c not in ["sales", "product"]]
        X = feat_df[feat_cols]
        y = feat_df["sales"]

        split = len(feat_df) - horizon
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train = y.iloc[:split]

        model = xgb.XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42
        )
        model.fit(X_train, y_train, verbose=False)
        return model.predict(X_test)
    except Exception as e:
        print(f"⚠️ XGBoost failed: {e}")
        return np.full(horizon, feat_df["sales"].mean())


# ─────────────────────────────────────────────
# 5. MAIN PIPELINE
# ─────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  REAL-WORLD PROJECT: RETAIL SALES FORECASTING")
    print("=" * 65)

    # Generate data
    df = generate_retail_sales(n_weeks=156, n_products=3)
    products = df["product"].unique().tolist()
    HORIZON = 13  # 13 weeks = 1 quarter

    print(f"\n📊 Dataset: {len(df)} rows, {len(products)} products, {df['date'].nunique()} weeks")
    print(f"   Products: {products}")
    print(f"   Forecast horizon: {HORIZON} weeks")

    all_results = []
    all_figs = []

    for product in products:
        print(f"\n{'─'*55}")
        print(f"  📦 Product: {product}")
        print(f"{'─'*55}")

        # Product series
        pdf = df[df["product"] == product].sort_values("date")
        series = pd.Series(
            pdf["sales"].values,
            index=pd.DatetimeIndex(pdf["date"]),
            name=product
        )

        train_series = series.iloc[:-HORIZON]
        test_series = series.iloc[-HORIZON:]

        # SARIMA
        print("   🔧 SARIMA baseline...")
        sarima_pred = sarima_forecast(train_series, HORIZON)

        # XGBoost
        print("   🌲 XGBoost...")
        feat_df = engineer_sales_features(df, product)
        xgb_pred = xgboost_forecast(feat_df, HORIZON)
        xgb_pred = np.maximum(xgb_pred, 0)

        # Naive (seasonal: same week last year)
        naive_pred = series.iloc[-HORIZON - 52: -52].values if len(series) >= HORIZON + 52 else np.full(HORIZON, train_series.mean())

        # Metrics
        for name, pred in [("SARIMA", sarima_pred), ("XGBoost", xgb_pred), ("Naive", naive_pred)]:
            mae = mean_absolute_error(test_series, pred)
            rmse = np.sqrt(mean_squared_error(test_series, pred))
            nonzero = test_series.values != 0
            mape = np.mean(np.abs((test_series.values[nonzero] - pred[nonzero]) / test_series.values[nonzero])) * 100
            all_results.append({
                "Product": product, "Model": name,
                "MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE (%)": round(mape, 2)
            })
            print(f"   {name:<10}: MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.2f}%")

        # Plot per product
        fig, ax = plt.subplots(figsize=(14, 4))
        ax.plot(train_series.iloc[-52:], color="#6B7280", linewidth=1.2, label="Train (last year)")
        ax.plot(test_series, color="#1F2937", linewidth=2, label="Actual")
        ax.plot(test_series.index, sarima_pred, color="#2563EB", linewidth=1.5, linestyle="--", label="SARIMA")
        ax.plot(test_series.index, xgb_pred, color="#10B981", linewidth=1.5, linestyle="--", label="XGBoost")
        ax.set_title(f"{product} — Q1 Forecast Comparison", fontsize=13, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        fname = f"sales_{product.lower().replace(' ', '_')}.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        print(f"   ✅ Saved: {fname}")
        plt.close(fig)

    # Summary table
    results_df = pd.DataFrame(all_results)
    print("\n\n📊 FULL RESULTS SUMMARY:")
    print("=" * 60)
    print(results_df.sort_values(["Product", "RMSE"]).to_string(index=False))

    print("\n✅ All product plots saved.")
    print("=" * 65)


if __name__ == "__main__":
    main()
