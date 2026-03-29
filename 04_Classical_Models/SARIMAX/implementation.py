"""
SARIMAX — Seasonal ARIMA with Exogenous Variables
===================================================
Complete implementation with:
- Intervention variable modeling (promotions, events)
- Exogenous regressor handling with lag options
- Forecasting with known future exogenous values
- Coefficient interpretation
- Comparison with SARIMA (no exogenous)

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
from typing import Optional, Tuple, List
import warnings
warnings.filterwarnings("ignore")


# ════════════════════════════════════════════════════════════
# 1. DATA GENERATION
# ════════════════════════════════════════════════════════════

def generate_sarimax_data(n_months: int = 96, seed: int = 42) -> pd.DataFrame:
    """
    Generate monthly retail sales with exogenous variables:
    - Trend + annual seasonality
    - Price (negative effect on sales)
    - Promotion flag (positive effect)
    - Holiday dummy (December spike)
    """
    np.random.seed(seed)
    dates = pd.date_range("2016-01", periods=n_months, freq="MS")
    t = np.arange(n_months)

    # Base series: trend + seasonality
    trend    = 500 + 1.5 * t
    season   = 80 * np.sin(2 * np.pi * t / 12) + 30 * np.sin(4 * np.pi * t / 12)
    noise    = np.random.normal(0, 20, n_months)

    # Exogenous: price index (mean-centered)
    price = 100 + 5 * np.sin(2 * np.pi * t / 24) + np.random.normal(0, 3, n_months)

    # Promotion: ~1/6 of months have promotions
    promo = (np.random.rand(n_months) < 0.18).astype(float)

    # Holiday (December)
    holiday = (pd.DatetimeIndex(dates).month == 12).astype(float)

    # True effect sizes
    beta_price   = -2.5   # each unit price increase → -2.5 units sales
    beta_promo   = 120.0  # promotions add 120 units
    beta_holiday = 200.0  # December adds 200 units

    sales = (trend + season + noise
             + beta_price  * (price - price.mean())
             + beta_promo  * promo
             + beta_holiday * holiday)

    return pd.DataFrame({
        "sales":   np.maximum(sales, 0).round(1),
        "price":   price.round(2),
        "promo":   promo,
        "holiday": holiday,
    }, index=dates)


# ════════════════════════════════════════════════════════════
# 2. SARIMAX FORECASTER
# ════════════════════════════════════════════════════════════

class SARIMAXForecaster:
    """
    Production-grade SARIMAX wrapper.
    Handles exogenous variable validation and forecasting.
    """

    def __init__(
        self,
        order:          Tuple = (1, 1, 1),
        seasonal_order: Tuple = (1, 1, 1, 12),
        exog_cols:      Optional[List[str]] = None
    ):
        self.order          = order
        self.seasonal_order = seasonal_order
        self.exog_cols      = exog_cols or []
        self.fit_result     = None
        self.train_df       = None

    def fit(self, df: pd.DataFrame, target_col: str = "sales") -> "SARIMAXForecaster":
        """
        Fit SARIMAX model.

        Parameters
        ----------
        df         : DataFrame with target + exogenous columns
        target_col : name of target column
        """
        self.target_col = target_col
        self.train_df   = df

        endog = df[target_col]
        exog  = df[self.exog_cols] if self.exog_cols else None

        model = SARIMAX(
            endog,
            exog=exog,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self.fit_result = model.fit(disp=False)

        label = f"SARIMAX{self.order}{self.seasonal_order}"
        print(f"✅ {label} fitted  (exog: {self.exog_cols})")
        print(f"   AIC: {self.fit_result.aic:.2f} | BIC: {self.fit_result.bic:.2f}")
        return self

    def summary(self):
        print(self.fit_result.summary())

    def print_exog_effects(self):
        """Print and interpret exogenous coefficient estimates."""
        if not self.exog_cols:
            print("No exogenous variables in this model.")
            return

        print("\n📋 Exogenous Variable Effects:")
        print("─" * 50)
        for col in self.exog_cols:
            coef  = self.fit_result.params.get(col, np.nan)
            pval  = self.fit_result.pvalues.get(col, np.nan)
            sig   = "***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else "ns"))
            print(f"  {col:<15}: coef = {coef:+.4f}  (p={pval:.4f}) {sig}")
        print("─" * 50)
        print("  Significance: *** p<0.001  ** p<0.01  * p<0.05  ns = not significant")

    def forecast(
        self,
        steps: int,
        future_exog: Optional[pd.DataFrame] = None,
        alpha: float = 0.05
    ) -> pd.DataFrame:
        """
        Generate forecast with confidence intervals.

        Parameters
        ----------
        steps       : forecast horizon
        future_exog : DataFrame with future exogenous values (required if model has exog)
        alpha       : CI significance level
        """
        if self.exog_cols and future_exog is None:
            raise ValueError(
                f"Model has exogenous variables {self.exog_cols}. "
                f"Provide future_exog for forecasting."
            )

        exog_fc = future_exog[self.exog_cols] if future_exog is not None else None
        pred    = self.fit_result.get_forecast(steps=steps, exog=exog_fc)
        mean    = pred.predicted_mean
        ci      = pred.conf_int(alpha=alpha)

        return pd.DataFrame({
            "forecast":  mean,
            "lower_ci":  ci.iloc[:, 0],
            "upper_ci":  ci.iloc[:, 1]
        })

    def plot_forecast(
        self,
        forecast_df: pd.DataFrame,
        actual: Optional[pd.Series] = None,
        n_history: int = 36,
        title: Optional[str] = None
    ) -> plt.Figure:
        title = title or f"SARIMAX{self.order}{self.seasonal_order} Forecast"
        fig, ax = plt.subplots(figsize=(14, 5))

        history = self.train_df[self.target_col].iloc[-n_history:]
        ax.plot(history, color="#9CA3AF", linewidth=1.3, label="Historical")
        ax.plot(forecast_df["forecast"], color="#2563EB", linewidth=2, label="Forecast")
        ax.fill_between(
            forecast_df.index,
            forecast_df["lower_ci"], forecast_df["upper_ci"],
            alpha=0.2, color="#2563EB", label="95% CI"
        )
        if actual is not None:
            ax.plot(actual, color="#EF4444", linewidth=1.8, linestyle="--", label="Actual")

        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        return fig


# ════════════════════════════════════════════════════════════
# 3. SARIMA vs SARIMAX COMPARISON
# ════════════════════════════════════════════════════════════

def compare_sarima_sarimax(
    train_df: pd.DataFrame,
    test_df:  pd.DataFrame,
    target:   str = "sales",
    exog_cols: List[str] = ["price", "promo", "holiday"]
) -> pd.DataFrame:
    """
    Compare SARIMA (no exogenous) vs SARIMAX (with exogenous).
    Shows the value added by including external information.
    """
    order          = (1, 1, 1)
    seasonal_order = (1, 1, 1, 12)
    h              = len(test_df)

    # SARIMA (no exogenous)
    print("\n1️⃣  Fitting SARIMA (no exogenous)...")
    sarima = SARIMAXForecaster(order, seasonal_order, exog_cols=[])
    sarima.fit(train_df, target)
    fc_sarima = sarima.forecast(h)

    # SARIMAX (with exogenous)
    print("\n2️⃣  Fitting SARIMAX (with exogenous)...")
    sarimax = SARIMAXForecaster(order, seasonal_order, exog_cols=exog_cols)
    sarimax.fit(train_df, target)
    fc_sarimax = sarimax.forecast(h, future_exog=test_df)
    sarimax.print_exog_effects()

    y_test = test_df[target].values
    rows   = []
    for name, fc_df in [("SARIMA",  fc_sarima), ("SARIMAX", fc_sarimax)]:
        fc_vals = fc_df["forecast"].values
        mae     = mean_absolute_error(y_test, fc_vals)
        rmse    = np.sqrt(mean_squared_error(y_test, fc_vals))
        nonzero = y_test != 0
        mape    = np.mean(np.abs((y_test[nonzero] - fc_vals[nonzero]) / y_test[nonzero])) * 100
        rows.append({"Model": name, "MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE (%)": round(mape, 2)})

    comp_df = pd.DataFrame(rows).sort_values("RMSE")
    print("\n📊 SARIMA vs SARIMAX Comparison:")
    print(comp_df.to_string(index=False))

    return comp_df, {"SARIMA": fc_sarima, "SARIMAX": fc_sarimax}, sarima, sarimax


# ════════════════════════════════════════════════════════════
# 4. VISUALIZATION
# ════════════════════════════════════════════════════════════

def plot_sarima_vs_sarimax(
    train_df:   pd.DataFrame,
    test_df:    pd.DataFrame,
    forecasts:  dict,
    target:     str = "sales"
) -> plt.Figure:
    """Visual comparison of SARIMA and SARIMAX forecasts."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=False)
    fig.suptitle("SARIMA vs SARIMAX: Value of Exogenous Variables", fontsize=14, fontweight="bold")

    history = train_df[target].iloc[-36:]
    test    = test_df[target]

    for ax, (name, fc_df), color in zip(
        axes,
        forecasts.items(),
        ["#EF4444", "#2563EB"]
    ):
        ax.plot(history, color="#9CA3AF", linewidth=1.2, label="Historical")
        ax.plot(test,    color="#1F2937", linewidth=2, label="Actual")
        ax.plot(fc_df["forecast"], color=color, linewidth=2, linestyle="--", label=name)
        ax.fill_between(fc_df.index, fc_df["lower_ci"], fc_df["upper_ci"],
                         alpha=0.15, color=color)
        ax.set_title(name)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════
# 5. MAIN
# ════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  SARIMAX DEMO — Retail Sales with Exogenous Variables")
    print("=" * 60)

    df = generate_sarimax_data(n_months=96)
    print(f"\n📊 Dataset: {len(df)} months | Columns: {list(df.columns)}")

    TEST_MONTHS = 12
    train_df = df.iloc[:-TEST_MONTHS]
    test_df  = df.iloc[-TEST_MONTHS:]
    print(f"   Train: {len(train_df)} | Test: {len(test_df)}")

    # Compare SARIMA vs SARIMAX
    comp_df, forecasts, sarima_m, sarimax_m = compare_sarima_sarimax(
        train_df, test_df,
        exog_cols=["price", "promo", "holiday"]
    )

    # Comparison plot
    fig1 = plot_sarima_vs_sarimax(train_df, test_df, forecasts)
    fig1.savefig("sarimax_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig1)

    print("\n💡 Interpretation:")
    print("   SARIMAX should outperform SARIMA because promotions and")
    print("   holidays directly drive sales — and are known in advance.")
    print("   Coefficient on 'promo' ≈ 120 shows its causal effect.")

    print("\n✅ Saved: sarimax_comparison.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
