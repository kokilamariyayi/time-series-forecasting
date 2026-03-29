"""
MA (Moving Average Model) and ARMA Implementation
===================================================
Covers:
- MA(q) process generation and identification
- ARMA(p, q) fitting and forecasting
- Model selection via ACF/PACF and information criteria
- Invertibility checking

Note: Both MA and ARMA are implemented as ARIMA(0,0,q) and ARIMA(p,0,q)
using statsmodels — the workhorse for classical ARMA estimation.

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, pacf, adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from itertools import product
from typing import Tuple, Optional, List
import warnings
warnings.filterwarnings("ignore")


# ════════════════════════════════════════════════════════════
# 1. PROCESS GENERATORS
# ════════════════════════════════════════════════════════════

def generate_ma_process(
    theta: List[float],
    n: int = 300,
    sigma: float = 1.0,
    seed: int = 42
) -> pd.Series:
    """
    Generate a stationary MA(q) process.

    Y_t = ε_t + θ₁ε_{t-1} + ... + θ_q ε_{t-q}

    Parameters
    ----------
    theta : MA coefficients [θ₁, θ₂, ..., θ_q]
    n     : number of observations
    sigma : noise standard deviation

    Returns
    -------
    pd.Series
    """
    np.random.seed(seed)
    q   = len(theta)
    eps = np.random.normal(0, sigma, n + q)
    y   = np.zeros(n + q)

    for t in range(q, n + q):
        y[t] = eps[t] + sum(theta[i] * eps[t - i - 1] for i in range(q))

    dates = pd.date_range("2018-01", periods=n, freq="MS")
    return pd.Series(y[q:], index=dates, name=f"MA({q})")


def generate_arma_process(
    phi: List[float],
    theta: List[float],
    n: int = 300,
    sigma: float = 1.0,
    seed: int = 42
) -> pd.Series:
    """
    Generate a stationary ARMA(p, q) process.

    Y_t = φ₁Y_{t-1} + ... + φ_p Y_{t-p} + ε_t + θ₁ε_{t-1} + ... + θ_q ε_{t-q}
    """
    np.random.seed(seed)
    p   = len(phi)
    q   = len(theta)
    buf = max(p, q)
    eps = np.random.normal(0, sigma, n + buf)
    y   = np.zeros(n + buf)

    for t in range(buf, n + buf):
        ar = sum(phi[i]   * y[t - i - 1]   for i in range(p))
        ma = sum(theta[j] * eps[t - j - 1] for j in range(q))
        y[t] = ar + eps[t] + ma

    dates = pd.date_range("2018-01", periods=n, freq="MS")
    return pd.Series(y[buf:], index=dates, name=f"ARMA({p},{q})")


# ════════════════════════════════════════════════════════════
# 2. MODEL IDENTIFICATION
# ════════════════════════════════════════════════════════════

def identify_ma_order(series: pd.Series, max_q: int = 20, alpha: float = 0.05) -> int:
    """
    Identify MA(q) order: the lag at which ACF cuts off.

    For MA(q): ACF is significant at lags 1..q, approximately zero after.
    """
    acf_vals, confint = acf(series, nlags=max_q, alpha=alpha)
    ci_half = confint[:, 1] - acf_vals

    sig_lags = [i for i in range(1, max_q + 1) if abs(acf_vals[i]) > ci_half[i]]
    q_suggest = max(sig_lags) if sig_lags else 0

    print(f"\n📊 MA Order Identification:")
    print(f"   Significant ACF lags: {sig_lags}")
    print(f"   Suggested q = {q_suggest}")
    return q_suggest


def grid_search_arma(
    series: pd.Series,
    p_range: range = range(0, 4),
    q_range: range = range(0, 4),
    criterion: str = "bic",
    verbose: bool = True
) -> Tuple[Tuple[int, int], pd.DataFrame]:
    """
    Grid search for ARMA(p, q) orders using AIC or BIC.

    Note: For stationary series with d=0 (ARIMA with d=0).

    Parameters
    ----------
    series    : stationary pd.Series
    p_range   : AR order search range
    q_range   : MA order search range
    criterion : 'aic' or 'bic'

    Returns
    -------
    best_order : (p, q)
    results_df : all models ranked by criterion
    """
    # Check stationarity
    adf_p = adfuller(series.dropna())[1]
    if adf_p > 0.05:
        print(f"⚠️ Series may be non-stationary (ADF p={adf_p:.4f}). "
              f"Consider differencing before fitting ARMA.")

    results = []
    for p, q in product(p_range, q_range):
        if p == 0 and q == 0:
            continue
        try:
            fit = ARIMA(series, order=(p, 0, q)).fit()
            results.append({
                "order": (p, q),
                "AIC":   round(fit.aic, 2),
                "BIC":   round(fit.bic, 2),
                "converged": True
            })
        except Exception:
            results.append({"order": (p, q), "AIC": np.inf, "BIC": np.inf, "converged": False})

    df = pd.DataFrame(results)
    df = df[df["converged"]].sort_values(criterion.upper()).reset_index(drop=True)

    best = df.iloc[0]["order"]
    if verbose:
        print(f"\n📊 ARMA Grid Search Results (top 5 by {criterion.upper()}):")
        print(df.head(5).to_string(index=False))
        print(f"\n✅ Best order: ARMA{best} ({criterion.upper()}={df.iloc[0][criterion.upper()]})")

    return best, df


# ════════════════════════════════════════════════════════════
# 3. MODEL FITTING AND FORECASTING
# ════════════════════════════════════════════════════════════

class ARMAForecaster:
    """
    Unified MA(q) and ARMA(p, q) forecaster.
    Uses ARIMA(p, 0, q) internally.
    """

    def __init__(self, p: int = 0, q: int = 1):
        self.p  = p
        self.q  = q
        self.fit_result = None
        self.train = None
        self.model_type = "MA" if p == 0 else "ARMA"

    def fit(self, series: pd.Series) -> "ARMAForecaster":
        self.train       = series
        self.fit_result  = ARIMA(series, order=(self.p, 0, self.q)).fit()
        print(f"✅ {self.model_type}({self.p},{self.q}) fitted")
        print(f"   AIC: {self.fit_result.aic:.2f} | BIC: {self.fit_result.bic:.2f}")
        return self

    def summary(self):
        print(self.fit_result.summary())

    def forecast(self, steps: int = 12, alpha: float = 0.05) -> pd.DataFrame:
        pred = self.fit_result.get_forecast(steps=steps)
        mean = pred.predicted_mean
        ci   = pred.conf_int(alpha=alpha)
        return pd.DataFrame({
            "forecast":  mean,
            "lower_ci":  ci.iloc[:, 0],
            "upper_ci":  ci.iloc[:, 1]
        })

    def diagnose(self) -> plt.Figure:
        residuals = self.fit_result.resid.dropna()
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        fig.suptitle(f"{self.model_type}({self.p},{self.q}) Residual Diagnostics",
                     fontsize=13, fontweight="bold")

        axes[0, 0].plot(residuals, color="#2563EB", linewidth=0.9)
        axes[0, 0].axhline(0, color="red", linestyle="--", linewidth=0.8)
        axes[0, 0].set_title("Residuals")
        axes[0, 0].grid(True, alpha=0.3)

        plot_acf(residuals, ax=axes[0, 1], lags=30, title="ACF of Residuals", color="#10B981")

        axes[1, 0].hist(residuals, bins=25, color="#F59E0B", edgecolor="white", alpha=0.8)
        axes[1, 0].set_title("Residuals Histogram")
        axes[1, 0].grid(True, alpha=0.3)

        from scipy import stats
        stats.probplot(residuals, plot=axes[1, 1])
        axes[1, 1].set_title("Q-Q Plot")

        for ax in axes.flatten():
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        plt.tight_layout()

        lb = acorr_ljungbox(residuals, lags=[10, 20], return_df=True)
        passed = (lb["lb_pvalue"] > 0.05).all()
        print("\n📋 Ljung-Box Test (H0: no autocorrelation in residuals):")
        print(lb.to_string())
        print("✅ White noise." if passed else "⚠️ Autocorrelation in residuals — try different order.")
        return fig

    def plot_forecast(
        self,
        forecast_df: pd.DataFrame,
        actual: Optional[pd.Series] = None,
        n_history: int = 60
    ) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(13, 4))
        ax.plot(self.train.iloc[-n_history:], color="#9CA3AF", linewidth=1.3, label="Historical")
        ax.plot(forecast_df["forecast"], color="#2563EB", linewidth=2,
                label=f"{self.model_type}({self.p},{self.q}) Forecast")
        ax.fill_between(forecast_df.index,
                         forecast_df["lower_ci"], forecast_df["upper_ci"],
                         alpha=0.2, color="#2563EB", label="95% CI")
        if actual is not None:
            ax.plot(actual, color="#EF4444", linewidth=1.5, linestyle="--", label="Actual")
        ax.set_title(f"{self.model_type}({self.p},{self.q}) Forecast", fontsize=13, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        return fig


# ════════════════════════════════════════════════════════════
# 4. ACF/PACF IDENTIFICATION PLOTS
# ════════════════════════════════════════════════════════════

def plot_identification_panel(series: pd.Series, title: str, lags: int = 30) -> plt.Figure:
    """Full ACF/PACF identification panel with interpretation guide."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 7))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    plot_acf( series, lags=lags, ax=axes[0], color="#2563EB",
              title="ACF — If cuts off at q: MA(q). If decays: AR or ARMA")
    plot_pacf(series, lags=lags, ax=axes[1], method="ywm", color="#10B981",
              title="PACF — If cuts off at p: AR(p). If decays: MA or ARMA")

    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════
# 5. MAIN DEMO
# ════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  MA & ARMA MODEL DEMO")
    print("=" * 60)

    # ── MA(3) ──
    print("\n──── MA(3) ────")
    theta = [0.7, 0.4, 0.2]
    ma3   = generate_ma_process(theta, n=250)
    train_ma, test_ma = ma3.iloc[:-20], ma3.iloc[-20:]

    fig1 = plot_identification_panel(train_ma, "MA(3) Generated Series — Identify ACF Cutoff at 3")
    fig1.savefig("ma_identification.png", dpi=150, bbox_inches="tight")
    plt.close(fig1)

    q = identify_ma_order(train_ma, max_q=15)
    ma_forecaster = ARMAForecaster(p=0, q=q)
    ma_forecaster.fit(train_ma)
    fc_df = ma_forecaster.forecast(steps=len(test_ma))

    diag_fig = ma_forecaster.diagnose()
    diag_fig.savefig("ma_diagnostics.png", dpi=150, bbox_inches="tight")
    plt.close(diag_fig)

    fc_fig = ma_forecaster.plot_forecast(fc_df, actual=test_ma)
    fc_fig.savefig("ma_forecast.png", dpi=150, bbox_inches="tight")
    plt.close(fc_fig)

    # ── ARMA(2, 1) ──
    print("\n──── ARMA(2,1) ────")
    arma21 = generate_arma_process(phi=[0.5, -0.2], theta=[0.4], n=250)
    train_a, test_a = arma21.iloc[:-20], arma21.iloc[-20:]

    fig2 = plot_identification_panel(train_a, "ARMA(2,1) — Both ACF and PACF Decay")
    fig2.savefig("arma_identification.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)

    best_order, _ = grid_search_arma(train_a, p_range=range(0, 4), q_range=range(0, 4))

    arma_forecaster = ARMAForecaster(p=best_order[0], q=best_order[1])
    arma_forecaster.fit(train_a)
    fc_arma = arma_forecaster.forecast(steps=len(test_a))

    fig3 = arma_forecaster.plot_forecast(fc_arma, actual=test_a)
    fig3.savefig("arma_forecast.png", dpi=150, bbox_inches="tight")
    plt.close(fig3)

    print("\n✅ Plots saved:")
    for f in ["ma_identification.png", "ma_diagnostics.png", "ma_forecast.png",
              "arma_identification.png", "arma_forecast.png"]:
        print(f"   {f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
