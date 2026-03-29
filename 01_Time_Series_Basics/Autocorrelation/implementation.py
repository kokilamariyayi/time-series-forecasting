"""
Autocorrelation: ACF and PACF Analysis
=======================================
Compute and visualize ACF/PACF plots.
Use them to identify AR and MA orders for ARIMA.

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import warnings
warnings.filterwarnings("ignore")


def generate_ar_process(phi, n=300, seed=42):
    np.random.seed(seed)
    p = len(phi)
    eps = np.random.normal(0, 1, n + p)
    y = np.zeros(n + p)
    for t in range(p, n + p):
        y[t] = sum(phi[i] * y[t-i-1] for i in range(p)) + eps[t]
    dates = pd.date_range("2018-01", periods=n, freq="MS")
    return pd.Series(y[p:], index=dates, name=f"AR({p})")


def generate_ma_process(theta, n=300, seed=42):
    np.random.seed(seed)
    q = len(theta)
    eps = np.random.normal(0, 1, n + q)
    y = np.zeros(n + q)
    for t in range(q, n + q):
        y[t] = eps[t] + sum(theta[i] * eps[t-i-1] for i in range(q))
    dates = pd.date_range("2018-01", periods=n, freq="MS")
    return pd.Series(y[q:], index=dates, name=f"MA({q})")


def plot_acf_pacf_panel(series, title="ACF / PACF Analysis", lags=30, figsize=(14, 8)):
    """Side-by-side ACF and PACF with interpretation guide."""
    fig, axes = plt.subplots(2, 1, figsize=figsize)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    plot_acf(series, lags=lags, ax=axes[0], color="#2563EB",
             title="ACF — Cuts off at q → MA(q) | Decays → AR or ARMA")
    plot_pacf(series, lags=lags, ax=axes[1], method="ywm", color="#10B981",
              title="PACF — Cuts off at p → AR(p) | Decays → MA or ARMA")

    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig


def identify_order(series, max_lags=30, alpha=0.05):
    """
    Heuristic: identify p and q from ACF/PACF patterns.
    Returns (p_suggestion, q_suggestion, interpretation).
    """
    acf_vals, acf_ci = acf(series, nlags=max_lags, alpha=alpha)
    pacf_vals, pacf_ci = pacf(series, nlags=max_lags, alpha=alpha)

    # Significant lags (outside CI)
    acf_sig  = [i for i in range(1, max_lags+1) if abs(acf_vals[i]) > (acf_ci[i,1] - acf_vals[i])]
    pacf_sig = [i for i in range(1, max_lags+1) if abs(pacf_vals[i]) > (pacf_ci[i,1] - pacf_vals[i])]

    q = max(acf_sig)  if acf_sig  else 0
    p = max(pacf_sig) if pacf_sig else 0

    if not acf_sig and not pacf_sig:
        interp = "White noise — no structure"
    elif acf_sig and not pacf_sig:
        interp = f"MA({q}) pattern — ACF cuts off at {q}, PACF decays"
    elif not acf_sig and pacf_sig:
        interp = f"AR({p}) pattern — PACF cuts off at {p}, ACF decays"
    else:
        interp = f"ARMA({p},{q}) — both ACF and PACF decay gradually"

    print(f"\n📊 ACF/PACF Analysis:")
    print(f"   Significant ACF lags:  {acf_sig}")
    print(f"   Significant PACF lags: {pacf_sig}")
    print(f"   Interpretation: {interp}")
    print(f"   Suggested order: ARIMA({p}, d, {q})")

    return p, q, interp


def main():
    print("=" * 55)
    print("  ACF / PACF ANALYSIS DEMO")
    print("=" * 55)

    cases = [
        ("AR(2)", generate_ar_process([0.6, -0.2])),
        ("MA(3)", generate_ma_process([0.7, 0.4, 0.2])),
        ("ARMA(1,1)", generate_ar_process([0.5])),   # simplified
    ]

    for name, series in cases:
        print(f"\n--- {name} ---")
        identify_order(series, max_lags=20)
        fig = plot_acf_pacf_panel(series, title=f"{name} — ACF/PACF")
        fname = f"acf_pacf_{name.lower().replace('(','').replace(')','').replace(',','_')}.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"✅ Saved: {fname}")

    print("\n" + "=" * 55)


if __name__ == "__main__":
    main()
