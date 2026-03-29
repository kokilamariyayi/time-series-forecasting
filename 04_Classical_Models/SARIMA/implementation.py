"""
SARIMA — Seasonal ARIMA Implementation
========================================
Complete SARIMA implementation with:
- Automatic seasonal period detection
- Grid search for optimal (p,d,q)(P,D,Q)[m]
- ACF/PACF seasonal pattern analysis
- Residual diagnostics
- Multi-step forecasting with confidence intervals

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, pacf, adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from itertools import product
from typing import Tuple, Optional, List
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. DATA UTILITIES
# ─────────────────────────────────────────────

def load_airpassengers() -> pd.Series:
    """Load or simulate the AirPassengers dataset (classic SARIMA benchmark)."""
    np.random.seed(42)
    dates = pd.date_range("1949-01", periods=144, freq="MS")
    t = np.arange(144)
    trend = 100 + 2.5 * t
    season = 30 * np.sin(2 * np.pi * t / 12) + 15 * np.sin(4 * np.pi * t / 12)
    noise = np.random.normal(0, 8, 144)
    multiplicative_season = (1 + 0.3 * np.sin(2 * np.pi * t / 12))
    values = trend * multiplicative_season + noise
    return pd.Series(np.maximum(values, 10), index=dates, name="AirPassengers")


def detect_seasonal_period(series: pd.Series, max_period: int = 52) -> int:
    """
    Detect dominant seasonal period from ACF.

    Finds the lag > 1 with the largest positive autocorrelation.
    """
    acf_vals = acf(series, nlags=max_period, fft=True)
    # Skip lag 0 (always 1.0) and lag 1
    candidate_lags = np.arange(2, max_period + 1)
    best_lag = candidate_lags[np.argmax(acf_vals[2:max_period + 1])]
    print(f"🔍 Detected seasonal period: m = {best_lag}")
    return int(best_lag)


# ─────────────────────────────────────────────
# 2. DIAGNOSTICS BEFORE FITTING
# ─────────────────────────────────────────────

def plot_seasonal_acf_pacf(series: pd.Series, m: int, lags: int = 48) -> plt.Figure:
    """
    Plot ACF and PACF with seasonal lags highlighted.
    Helps identify P, D, Q orders.
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig.suptitle(f"ACF/PACF with Seasonal Period m={m} Highlighted", fontsize=14, fontweight="bold")

    plot_acf(series, lags=lags, ax=axes[0], color="#2563EB", title="ACF")
    plot_pacf(series, lags=lags, ax=axes[1], method="ywm", color="#10B981", title="PACF")

    # Highlight seasonal lags
    for ax in axes:
        for k in range(1, lags // m + 1):
            ax.axvline(x=k * m, color="#EF4444", linestyle="--", linewidth=1.2, alpha=0.6,
                       label=f"Seasonal lag {k*m}" if k == 1 else "")
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(["ACF", "95% CI", "Seasonal lags"], fontsize=9, loc="upper right")
    plt.tight_layout()
    return fig


def check_seasonal_stationarity(series: pd.Series, m: int) -> dict:
    """Test if seasonal differencing is needed."""
    print("\n📋 Seasonal Stationarity Check:")

    adf_orig = adfuller(series)[1]
    print(f"   Original ADF p-value:       {adf_orig:.4f}  {'✅' if adf_orig < 0.05 else '❌'}")

    seasonal_diff = series.diff(m).dropna()
    adf_sdiff = adfuller(seasonal_diff)[1]
    print(f"   After seasonal diff ADF:    {adf_sdiff:.4f}  {'✅' if adf_sdiff < 0.05 else '❌'}")

    regular_diff = series.diff(1).dropna()
    adf_rdiff = adfuller(regular_diff)[1]
    print(f"   After regular diff ADF:     {adf_rdiff:.4f}  {'✅' if adf_rdiff < 0.05 else '❌'}")

    return {
        "D": 1 if adf_orig > 0.05 else 0,
        "d": 1 if adf_sdiff > 0.05 else 0
    }


# ─────────────────────────────────────────────
# 3. ORDER SELECTION
# ─────────────────────────────────────────────

def grid_search_sarima(
    series: pd.Series,
    m: int,
    p_range: range = range(0, 3),
    d_range: range = range(0, 2),
    q_range: range = range(0, 3),
    P_range: range = range(0, 2),
    D_range: range = range(0, 2),
    Q_range: range = range(0, 2),
    criterion: str = "aic",
    verbose: bool = True
) -> Tuple[tuple, pd.DataFrame]:
    """
    Grid search over SARIMA(p,d,q)(P,D,Q)[m] parameter space.

    Parameters
    ----------
    series : pd.Series
    m : int — seasonal period
    p_range ... Q_range : search ranges
    criterion : 'aic' or 'bic'
    verbose : bool

    Returns
    -------
    best_order : ((p,d,q),(P,D,Q))
    results_df : sorted DataFrame of all tried models
    """
    results = []
    total = (len(p_range) * len(d_range) * len(q_range) *
             len(P_range) * len(D_range) * len(Q_range))
    print(f"\n🔍 Grid searching {total} SARIMA configurations...")

    for (p, d, q, P, D, Q) in product(p_range, d_range, q_range, P_range, D_range, Q_range):
        if p + q + P + Q == 0:
            continue  # Skip null model
        try:
            model = SARIMAX(series, order=(p, d, q), seasonal_order=(P, D, Q, m))
            fit = model.fit(disp=False)
            results.append({
                "order": (p, d, q),
                "seasonal_order": (P, D, Q, m),
                "AIC": round(fit.aic, 2),
                "BIC": round(fit.bic, 2),
                "converged": True
            })
        except Exception:
            pass

    df = pd.DataFrame(results)
    df = df[df["converged"]].sort_values(criterion.upper()).reset_index(drop=True)

    best_row = df.iloc[0]
    best_order = (best_row["order"], best_row["seasonal_order"])

    if verbose:
        print(f"\n📊 Top 5 Models by {criterion.upper()}:")
        print(df[["order", "seasonal_order", "AIC", "BIC"]].head(5).to_string(index=False))
        print(f"\n✅ Best: SARIMA{best_order[0]}{best_order[1]} ({criterion.upper()}={best_row[criterion.upper()]})")

    return best_order, df


# ─────────────────────────────────────────────
# 4. FORECASTER CLASS
# ─────────────────────────────────────────────

class SARIMAForecaster:
    """
    Production-grade SARIMA forecaster with full diagnostics.
    """

    def __init__(self, order: tuple = (1, 1, 1), seasonal_order: tuple = (1, 1, 1, 12)):
        self.order = order
        self.seasonal_order = seasonal_order
        self.fit_result = None
        self.train = None

    def fit(self, series: pd.Series) -> "SARIMAForecaster":
        model = SARIMAX(
            series,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        self.fit_result = model.fit(disp=False)
        self.train = series

        print(f"✅ SARIMA{self.order}{self.seasonal_order} fitted")
        print(f"   AIC: {self.fit_result.aic:.2f} | BIC: {self.fit_result.bic:.2f}")
        return self

    def summary(self):
        if self.fit_result is None:
            raise ValueError("Model not fitted.")
        print(self.fit_result.summary())

    def diagnose(self) -> plt.Figure:
        """Four-panel residual diagnostic plot."""
        if self.fit_result is None:
            raise ValueError("Model not fitted.")

        residuals = self.fit_result.resid

        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        fig.suptitle(f"SARIMA{self.order}{self.seasonal_order} — Residual Diagnostics",
                     fontsize=14, fontweight="bold")

        axes[0, 0].plot(residuals, color="#2563EB", linewidth=0.8)
        axes[0, 0].axhline(0, color="red", linestyle="--", linewidth=0.8)
        axes[0, 0].set_title("Residuals Over Time")
        axes[0, 0].grid(True, alpha=0.3)

        plot_acf(residuals, ax=axes[0, 1], lags=40, title="ACF of Residuals", color="#10B981")

        axes[1, 0].hist(residuals, bins=30, color="#F59E0B", edgecolor="white", alpha=0.8)
        axes[1, 0].set_title("Residuals Histogram")
        axes[1, 0].grid(True, alpha=0.3)

        from scipy import stats
        stats.probplot(residuals, plot=axes[1, 1])
        axes[1, 1].set_title("Q-Q Plot")

        for ax in axes.flatten():
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        plt.tight_layout()

        lb = acorr_ljungbox(residuals, lags=[12, 24], return_df=True)
        print("\n📋 Ljung-Box Test:")
        print(lb.to_string())
        passed = (lb["lb_pvalue"] > 0.05).all()
        print("✅ Residuals are white noise." if passed else "⚠️ Residuals show autocorrelation.")

        return fig

    def forecast(self, steps: int = 12, alpha: float = 0.05) -> pd.DataFrame:
        """Generate forecast with confidence intervals."""
        if self.fit_result is None:
            raise ValueError("Model not fitted.")

        pred = self.fit_result.get_forecast(steps=steps)
        mean = pred.predicted_mean
        ci = pred.conf_int(alpha=alpha)

        return pd.DataFrame({
            "forecast": mean,
            "lower_ci": ci.iloc[:, 0],
            "upper_ci": ci.iloc[:, 1]
        })

    def plot_forecast(
        self,
        forecast_df: pd.DataFrame,
        actual: Optional[pd.Series] = None,
        n_history: int = 48
    ) -> plt.Figure:
        """Forecast plot with historical context and CI band."""
        fig, ax = plt.subplots(figsize=(14, 5))

        history = self.train.iloc[-n_history:]
        ax.plot(history, color="#6B7280", linewidth=1.5, label="Historical")
        ax.plot(forecast_df["forecast"], color="#2563EB", linewidth=2, label="Forecast")
        ax.fill_between(
            forecast_df.index,
            forecast_df["lower_ci"],
            forecast_df["upper_ci"],
            alpha=0.2, color="#2563EB", label="95% CI"
        )
        if actual is not None:
            ax.plot(actual, color="#EF4444", linewidth=1.5, linestyle="--", label="Actual")

        ax.set_title(f"SARIMA{self.order}{self.seasonal_order} Forecast", fontsize=14, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        return fig


# ─────────────────────────────────────────────
# 5. MAIN DEMO
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  SARIMA FORECASTING DEMO — AirPassengers")
    print("=" * 60)

    # Data
    series = load_airpassengers()
    log_series = np.log(series)  # Log to stabilize variance (multiplicative → additive)
    train = log_series.iloc[:-24]
    test = log_series.iloc[-24:]
    print(f"\n📊 {len(train)} train | {len(test)} test (log-transformed)")

    # Seasonal period detection
    m = detect_seasonal_period(train)

    # ACF/PACF
    fig1 = plot_seasonal_acf_pacf(train.diff(m).diff(1).dropna(), m=m)
    fig1.savefig("sarima_acf_pacf.png", dpi=150, bbox_inches="tight")
    print("✅ Saved: sarima_acf_pacf.png")

    # Stationarity
    check_seasonal_stationarity(train, m=m)

    # Grid search (small range for demo speed)
    best_order, _ = grid_search_sarima(
        train, m=m,
        p_range=range(0, 2), d_range=range(0, 2), q_range=range(0, 2),
        P_range=range(0, 2), D_range=range(0, 2), Q_range=range(0, 2),
        criterion="aic"
    )

    # Fit
    forecaster = SARIMAForecaster(order=best_order[0], seasonal_order=best_order[1])
    forecaster.fit(train)

    # Diagnose
    diag_fig = forecaster.diagnose()
    diag_fig.savefig("sarima_diagnostics.png", dpi=150, bbox_inches="tight")

    # Forecast (on log scale)
    forecast_df = forecaster.forecast(steps=len(test))
    # Back-transform from log
    forecast_orig = np.exp(forecast_df)

    # Plot on original scale
    forecaster_orig = SARIMAForecaster(order=best_order[0], seasonal_order=best_order[1])
    forecaster_orig.fit(train)
    forecaster_orig.train = train  # keep log train for history
    fig2 = forecaster_orig.plot_forecast(forecast_df, actual=test)
    fig2.savefig("sarima_forecast.png", dpi=150, bbox_inches="tight")

    # Evaluate on log scale
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    mae = mean_absolute_error(test.values, forecast_df["forecast"].values)
    rmse = np.sqrt(mean_squared_error(test.values, forecast_df["forecast"].values))
    print(f"\n📊 Test Evaluation (log scale):")
    print(f"   MAE:  {mae:.4f}")
    print(f"   RMSE: {rmse:.4f}")

    print("\n✅ All plots saved.")
    print("=" * 60)


if __name__ == "__main__":
    main()
