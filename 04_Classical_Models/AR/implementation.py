"""
AR (AutoRegressive) Model Implementation
==========================================
Complete implementation of AR(p) models with:
- Yule-Walker and OLS parameter estimation
- Order selection via AIC/BIC/PACF
- Residual diagnostics
- Forecasting with confidence intervals

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.stattools import pacf, adfuller, acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_pacf, plot_acf
from typing import Tuple, Optional, List
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. DATA
# ─────────────────────────────────────────────

def generate_ar_process(
    phi: List[float],
    n: int = 200,
    sigma: float = 1.0,
    seed: int = 42
) -> pd.Series:
    """
    Generate an AR(p) process.

    Parameters
    ----------
    phi : list of AR coefficients [φ₁, φ₂, ..., φ_p]
    n : number of observations
    sigma : noise standard deviation

    Returns
    -------
    pd.Series with generated AR process
    """
    np.random.seed(seed)
    p = len(phi)
    eps = np.random.normal(0, sigma, n + p)
    y = np.zeros(n + p)

    for t in range(p, n + p):
        y[t] = sum(phi[i] * y[t - i - 1] for i in range(p)) + eps[t]

    dates = pd.date_range("2018-01", periods=n, freq="MS")
    return pd.Series(y[p:], index=dates, name=f"AR({p})")


# ─────────────────────────────────────────────
# 2. ORDER SELECTION
# ─────────────────────────────────────────────

def select_ar_order_pacf(series: pd.Series, max_lags: int = 30, alpha: float = 0.05) -> int:
    """
    Select AR order from PACF: last significant lag before cutoff.

    Parameters
    ----------
    series : pd.Series
    max_lags : int — maximum lags to consider
    alpha : float — significance level for CI

    Returns
    -------
    int : suggested order p
    """
    pacf_vals, confint = pacf(series, nlags=max_lags, alpha=alpha)
    # Confidence interval half-width
    ci = confint[:, 1] - pacf_vals  # upper - estimate

    significant = [i for i in range(1, max_lags + 1) if abs(pacf_vals[i]) > ci[i]]

    if not significant:
        print("⚠️ No significant PACF lags found. Suggesting AR(1).")
        return 1

    p = max(significant)
    print(f"✅ PACF suggests AR order: p = {p}")
    return p


def select_ar_order_ic(
    series: pd.Series,
    max_lags: int = 20,
    criterion: str = "aic"
) -> Tuple[int, pd.DataFrame]:
    """
    Select AR order by minimizing AIC or BIC.

    Returns
    -------
    best_p : int
    results_df : DataFrame with all orders and their IC values
    """
    rows = []
    for p in range(1, max_lags + 1):
        try:
            fit = AutoReg(series, lags=p, old_names=False).fit()
            rows.append({
                "p": p,
                "AIC": round(fit.aic, 2),
                "BIC": round(fit.bic, 2)
            })
        except Exception:
            pass

    df = pd.DataFrame(rows)
    best_p = int(df.loc[df[criterion.upper()].idxmin(), "p"])

    print(f"\n📊 Order Selection by {criterion.upper()} (top 5):")
    print(df.sort_values(criterion.upper()).head(5).to_string(index=False))
    print(f"\n✅ Best AR order: p = {best_p}")

    return best_p, df


# ─────────────────────────────────────────────
# 3. FITTING & FORECASTING
# ─────────────────────────────────────────────

class ARForecaster:
    """
    AutoRegressive model wrapper with diagnostics and forecasting.
    """

    def __init__(self, p: int = 1):
        self.p = p
        self.fit_result = None
        self.train = None

    def fit(self, series: pd.Series) -> "ARForecaster":
        """Fit AR(p) model using OLS."""
        self.train = series

        # Check stationarity first
        adf_pval = adfuller(series)[1]
        if adf_pval > 0.05:
            print(f"⚠️ Series may be non-stationary (ADF p={adf_pval:.4f}). Consider differencing.")

        model = AutoReg(series, lags=self.p, old_names=False)
        self.fit_result = model.fit()

        print(f"✅ AR({self.p}) fitted")
        print(f"   AIC: {self.fit_result.aic:.2f} | BIC: {self.fit_result.bic:.2f}")
        print(f"   Coefficients: {dict(zip(self.fit_result.params.index, self.fit_result.params.values.round(4)))}")
        return self

    def diagnose(self) -> plt.Figure:
        """Residual diagnostics: time plot, ACF, Q-Q."""
        if self.fit_result is None:
            raise ValueError("Model not fitted.")

        residuals = self.fit_result.resid.dropna()

        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        fig.suptitle(f"AR({self.p}) Residual Diagnostics", fontsize=14, fontweight="bold")

        # 1. Residuals over time
        axes[0, 0].plot(residuals, color="#2563EB", linewidth=1)
        axes[0, 0].axhline(0, color="red", linestyle="--", linewidth=0.8)
        axes[0, 0].set_title("Residuals Over Time")
        axes[0, 0].grid(True, alpha=0.3)

        # 2. ACF of residuals
        plot_acf(residuals, ax=axes[0, 1], lags=30, title="ACF of Residuals", color="#10B981")

        # 3. Histogram
        axes[1, 0].hist(residuals, bins=25, color="#F59E0B", edgecolor="white", alpha=0.8)
        axes[1, 0].set_title("Residuals Histogram")
        axes[1, 0].grid(True, alpha=0.3)

        # 4. Q-Q plot
        from scipy import stats
        stats.probplot(residuals, plot=axes[1, 1])
        axes[1, 1].set_title("Q-Q Plot (Normality)")

        for ax in axes.flatten():
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        plt.tight_layout()

        # Ljung-Box test
        lb = acorr_ljungbox(residuals, lags=[10, 20], return_df=True)
        print("\n📋 Ljung-Box Test:")
        print(lb.to_string())
        passed = (lb["lb_pvalue"] > 0.05).all()
        print("✅ Residuals: white noise" if passed else "⚠️ Residuals: autocorrelation present")

        return fig

    def forecast(self, steps: int = 12, alpha: float = 0.05) -> pd.DataFrame:
        """
        Out-of-sample forecast with confidence intervals.

        Parameters
        ----------
        steps : int — forecast horizon
        alpha : float — for (1-alpha)×100% CI

        Returns
        -------
        pd.DataFrame with columns: forecast, lower_ci, upper_ci
        """
        if self.fit_result is None:
            raise ValueError("Model not fitted.")

        n = len(self.train)
        pred = self.fit_result.get_prediction(start=n, end=n + steps - 1)
        mean = pred.predicted_mean

        # Confidence interval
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
        n_history: int = 60
    ) -> plt.Figure:
        """Plot historical data, forecast, and confidence intervals."""
        fig, ax = plt.subplots(figsize=(14, 5))

        history = self.train.iloc[-n_history:]
        ax.plot(history, color="#6B7280", linewidth=1.5, label="Historical")
        ax.plot(forecast_df["forecast"], color="#2563EB", linewidth=2, label=f"AR({self.p}) Forecast")
        ax.fill_between(
            forecast_df.index,
            forecast_df["lower_ci"],
            forecast_df["upper_ci"],
            alpha=0.2, color="#2563EB", label="95% CI"
        )
        if actual is not None:
            ax.plot(actual, color="#EF4444", linewidth=1.5, linestyle="--", label="Actual")

        ax.set_title(f"AR({self.p}) Forecast", fontsize=14, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        return fig


# ─────────────────────────────────────────────
# 4. VISUALIZATION HELPERS
# ─────────────────────────────────────────────

def plot_pacf_for_order(series: pd.Series, max_lags: int = 40) -> plt.Figure:
    """PACF plot with guidance annotation."""
    fig, ax = plt.subplots(figsize=(12, 4))
    plot_pacf(series, lags=max_lags, ax=ax, method="ywm", color="#2563EB",
              title="PACF — Use cutoff to identify AR order (p)")
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# 5. MAIN DEMO
# ─────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  AR MODEL DEMO")
    print("=" * 55)

    # Generate AR(3) data
    phi_true = [0.6, -0.2, 0.15]
    series = generate_ar_process(phi=phi_true, n=300)
    print(f"\n📊 Generated AR(3) series: {len(series)} observations")
    print(f"   True coefficients: {phi_true}")

    # Train-test split
    train, test = series.iloc[:-30], series.iloc[-30:]

    # 1. PACF order selection
    print("\n🔍 Selecting order from PACF...")
    fig_pacf = plot_pacf_for_order(train)
    fig_pacf.savefig("ar_pacf.png", dpi=150, bbox_inches="tight")
    p_pacf = select_ar_order_pacf(train, max_lags=20)

    # 2. IC-based order selection
    print("\n🔍 Selecting order by AIC...")
    p_best, ic_df = select_ar_order_ic(train, max_lags=15, criterion="aic")

    # 3. Fit model
    forecaster = ARForecaster(p=p_best)
    forecaster.fit(train)

    # 4. Diagnose
    diag_fig = forecaster.diagnose()
    diag_fig.savefig("ar_diagnostics.png", dpi=150, bbox_inches="tight")

    # 5. Forecast
    forecast_df = forecaster.forecast(steps=len(test))
    forecast_fig = forecaster.plot_forecast(forecast_df, actual=test)
    forecast_fig.savefig("ar_forecast.png", dpi=150, bbox_inches="tight")

    # 6. Evaluate
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    mae = mean_absolute_error(test.values, forecast_df["forecast"].values)
    rmse = np.sqrt(mean_squared_error(test.values, forecast_df["forecast"].values))
    print(f"\n📊 Test Evaluation:")
    print(f"   MAE:  {mae:.4f}")
    print(f"   RMSE: {rmse:.4f}")

    print("\n✅ Plots saved: ar_pacf.png, ar_diagnostics.png, ar_forecast.png")
    print("=" * 55)


if __name__ == "__main__":
    main()
