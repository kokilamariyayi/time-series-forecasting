"""
ARIMA — AutoRegressive Integrated Moving Average
=================================================
Complete, production-grade ARIMA implementation with:
- Automatic order selection (auto_arima grid search)
- Residual diagnostics
- Forecasting with confidence intervals
- Model evaluation

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from itertools import product
from typing import Optional, Tuple, List
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. DATA UTILITIES
# ─────────────────────────────────────────────

def train_test_split_ts(series: pd.Series, test_size: float = 0.2) -> Tuple[pd.Series, pd.Series]:
    """Split a time series preserving temporal order."""
    n_test = int(len(series) * test_size)
    return series.iloc[:-n_test], series.iloc[-n_test:]


def generate_arima_data(p: int = 1, d: int = 1, q: int = 1, n: int = 200, seed: int = 42) -> pd.Series:
    """Generate synthetic ARIMA(p,d,q) data for testing."""
    np.random.seed(seed)
    dates = pd.date_range("2018-01", periods=n, freq="MS")
    # Simple simulation
    y = np.zeros(n)
    eps = np.random.normal(0, 1, n)
    for t in range(max(p, q), n):
        ar = sum(0.5 / (i + 1) * y[t - i - 1] for i in range(p))
        ma = sum(0.3 / (i + 1) * eps[t - i - 1] for i in range(q))
        y[t] = ar + ma + eps[t]
    # Integrate d times
    for _ in range(d):
        y = np.cumsum(y)
    return pd.Series(y + 100, index=dates, name=f"ARIMA({p},{d},{q})")


# ─────────────────────────────────────────────
# 2. ORDER SELECTION
# ─────────────────────────────────────────────

def suggest_differencing(series: pd.Series, alpha: float = 0.05) -> int:
    """Suggest differencing order d using ADF test."""
    temp = series.copy()
    for d in range(4):
        p_val = adfuller(temp.dropna())[1]
        if p_val < alpha:
            return d
        temp = temp.diff(1)
    return 3


def grid_search_arima(
    series: pd.Series,
    p_range: range = range(0, 4),
    d_range: range = range(0, 3),
    q_range: range = range(0, 4),
    criterion: str = "aic",
    verbose: bool = True
) -> Tuple[Tuple[int, int, int], pd.DataFrame]:
    """
    Grid search over ARIMA(p, d, q) parameter space.

    Parameters
    ----------
    series : pd.Series
    p_range, d_range, q_range : range objects
    criterion : 'aic' or 'bic'
    verbose : bool

    Returns
    -------
    best_order : (p, d, q)
    results_df : DataFrame with all model results sorted by criterion
    """
    results = []

    for p, d, q in product(p_range, d_range, q_range):
        if p == 0 and q == 0:
            continue  # No model
        try:
            model = ARIMA(series, order=(p, d, q))
            fit = model.fit()
            results.append({
                "order": (p, d, q),
                "AIC": round(fit.aic, 2),
                "BIC": round(fit.bic, 2),
                "converged": True
            })
        except Exception:
            results.append({"order": (p, d, q), "AIC": np.inf, "BIC": np.inf, "converged": False})

    df = pd.DataFrame(results)
    df = df[df["converged"]].sort_values(criterion.upper()).reset_index(drop=True)

    best_order = df.iloc[0]["order"]

    if verbose:
        print(f"\n🔍 Grid Search Results (top 5 by {criterion.upper()}):")
        print(df.head(5).to_string(index=False))
        print(f"\n✅ Best order: ARIMA{best_order} ({criterion.upper()}={df.iloc[0][criterion.upper()]})")

    return best_order, df


# ─────────────────────────────────────────────
# 3. MODEL FITTING & DIAGNOSTICS
# ─────────────────────────────────────────────

class ARIMAForecaster:
    """
    Production-grade ARIMA wrapper with diagnostics and forecasting.
    """

    def __init__(self, order: Tuple[int, int, int] = (1, 1, 1)):
        self.order = order
        self.model = None
        self.fit_result = None
        self.train = None

    def fit(self, series: pd.Series) -> "ARIMAForecaster":
        """Fit ARIMA model."""
        self.train = series
        self.model = ARIMA(series, order=self.order)
        self.fit_result = self.model.fit()
        print(f"✅ ARIMA{self.order} fitted successfully")
        print(f"   AIC: {self.fit_result.aic:.2f} | BIC: {self.fit_result.bic:.2f}")
        return self

    def summary(self):
        """Print model summary."""
        if self.fit_result is None:
            raise ValueError("Model not fitted. Call .fit() first.")
        print(self.fit_result.summary())

    def diagnose(self, figsize: Tuple = (14, 10)):
        """
        Full residual diagnostic:
        - Residuals plot
        - ACF of residuals
        - Q-Q plot
        - Ljung-Box test
        """
        if self.fit_result is None:
            raise ValueError("Model not fitted.")

        residuals = self.fit_result.resid

        fig = plt.figure(figsize=figsize)
        fig.suptitle(f"ARIMA{self.order} — Residual Diagnostics", fontsize=14, fontweight="bold")
        gs = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.35)

        # 1. Residuals over time
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(residuals, color="#2563EB", linewidth=1)
        ax1.axhline(0, color="red", linestyle="--", linewidth=0.8)
        ax1.set_title("Residuals Over Time")
        ax1.grid(True, alpha=0.3)

        # 2. ACF of residuals
        ax2 = fig.add_subplot(gs[1, 0])
        plot_acf(residuals, ax=ax2, lags=30, color="#10B981", title="ACF of Residuals")

        # 3. Q-Q plot
        ax3 = fig.add_subplot(gs[1, 1])
        from scipy import stats
        stats.probplot(residuals, plot=ax3)
        ax3.set_title("Q-Q Plot (Normality Check)")

        plt.tight_layout()

        # Ljung-Box test
        lb = acorr_ljungbox(residuals, lags=[10, 20], return_df=True)
        print("\n📋 Ljung-Box Test (H0: No autocorrelation in residuals):")
        print(lb.to_string())
        conclusion = "✅ Residuals appear white noise." if (lb["lb_pvalue"] > 0.05).all() \
            else "⚠️ Residuals show autocorrelation — consider different (p,q)."
        print(f"\n{conclusion}")

        return fig

    def forecast(
        self,
        steps: int = 12,
        alpha: float = 0.05
    ) -> pd.DataFrame:
        """
        Generate out-of-sample forecasts with confidence intervals.

        Parameters
        ----------
        steps : int
            Forecast horizon.
        alpha : float
            Significance level for CI (0.05 → 95% CI).

        Returns
        -------
        pd.DataFrame with columns: forecast, lower_ci, upper_ci
        """
        if self.fit_result is None:
            raise ValueError("Model not fitted.")

        pred = self.fit_result.get_forecast(steps=steps)
        mean = pred.predicted_mean
        ci = pred.conf_int(alpha=alpha)

        result = pd.DataFrame({
            "forecast": mean,
            "lower_ci": ci.iloc[:, 0],
            "upper_ci": ci.iloc[:, 1]
        })
        return result

    def plot_forecast(
        self,
        forecast_df: pd.DataFrame,
        actual: Optional[pd.Series] = None,
        n_history: int = 50,
        title: str = None
    ):
        """Plot forecast with confidence intervals and optional actual values."""
        fig, ax = plt.subplots(figsize=(14, 5))
        title = title or f"ARIMA{self.order} Forecast"

        # Historical data (last n_history points)
        history = self.train.iloc[-n_history:]
        ax.plot(history, color="#6B7280", linewidth=1.5, label="Historical")

        # Forecast
        ax.plot(forecast_df["forecast"], color="#2563EB", linewidth=2, label="Forecast")
        ax.fill_between(
            forecast_df.index,
            forecast_df["lower_ci"],
            forecast_df["upper_ci"],
            alpha=0.2, color="#2563EB", label="95% CI"
        )

        # Actual test values (if provided)
        if actual is not None:
            ax.plot(actual, color="#EF4444", linewidth=1.5, linestyle="--", label="Actual")

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        return fig


# ─────────────────────────────────────────────
# 4. EVALUATION METRICS
# ─────────────────────────────────────────────

def evaluate_forecast(actual: pd.Series, predicted: pd.Series) -> dict:
    """
    Compute standard forecast evaluation metrics.

    Returns dict with MAE, RMSE, MAPE, SMAPE.
    """
    actual = np.array(actual)
    predicted = np.array(predicted)
    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    
    # Avoid division by zero in MAPE
    nonzero = actual != 0
    mape = np.mean(np.abs(errors[nonzero] / actual[nonzero])) * 100
    smape = np.mean(2 * np.abs(errors) / (np.abs(actual) + np.abs(predicted))) * 100

    metrics = {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAPE (%)": round(mape, 4),
        "SMAPE (%)": round(smape, 4)
    }

    print("\n📊 Forecast Evaluation:")
    for k, v in metrics.items():
        print(f"   {k:<12}: {v}")

    return metrics


# ─────────────────────────────────────────────
# 5. MAIN DEMO
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  ARIMA FORECASTING DEMO")
    print("=" * 60)

    # --- Generate data ---
    series = generate_arima_data(p=1, d=1, q=1, n=150)
    train, test = train_test_split_ts(series, test_size=0.2)
    print(f"\n📊 Data: {len(train)} train, {len(test)} test observations")

    # --- ACF/PACF analysis ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    diff_series = train.diff().dropna()
    plot_acf(diff_series, ax=axes[0], lags=30, title="ACF (After 1st Difference)")
    plot_pacf(diff_series, ax=axes[1], lags=30, title="PACF (After 1st Difference)")
    plt.tight_layout()
    plt.savefig("arima_acf_pacf.png", dpi=150, bbox_inches="tight")
    print("✅ Saved: arima_acf_pacf.png")

    # --- Grid search ---
    print("\n🔍 Grid search for best ARIMA order...")
    best_order, _ = grid_search_arima(train, p_range=range(0, 3), d_range=range(0, 3), q_range=range(0, 3))

    # --- Fit model ---
    forecaster = ARIMAForecaster(order=best_order)
    forecaster.fit(train)
    forecaster.summary()

    # --- Diagnostics ---
    diag_fig = forecaster.diagnose()
    diag_fig.savefig("arima_diagnostics.png", dpi=150, bbox_inches="tight")
    print("✅ Saved: arima_diagnostics.png")

    # --- Forecast ---
    forecast_df = forecaster.forecast(steps=len(test))
    forecast_fig = forecaster.plot_forecast(forecast_df, actual=test)
    forecast_fig.savefig("arima_forecast.png", dpi=150, bbox_inches="tight")
    print("✅ Saved: arima_forecast.png")

    # --- Evaluate ---
    evaluate_forecast(test, forecast_df["forecast"])

    print("\n" + "=" * 60)
    print("  ARIMA DEMO COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
