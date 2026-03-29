"""
Time Series Components: Trend, Seasonality, Noise
==================================================
Decompose a time series into its fundamental building blocks.

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from statsmodels.tsa.seasonal import seasonal_decompose, STL
from typing import Literal, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. DATA LOADING UTILITIES
# ─────────────────────────────────────────────

def load_airpassengers() -> pd.Series:
    """Load the classic AirPassengers dataset."""
    try:
        from statsmodels.datasets import get_rdataset
        data = get_rdataset("AirPassengers").data
        data.index = pd.date_range(start="1949-01", periods=len(data), freq="MS")
        return data["value"]
    except Exception:
        # Fallback: generate synthetic airline-like data
        np.random.seed(42)
        dates = pd.date_range(start="1949-01", periods=144, freq="MS")
        trend = np.linspace(100, 600, 144)
        seasonality = 50 * np.sin(2 * np.pi * np.arange(144) / 12)
        noise = np.random.normal(0, 15, 144)
        values = trend + seasonality + noise
        return pd.Series(values, index=dates, name="AirPassengers")


def generate_synthetic_series(
    n: int = 200,
    trend_slope: float = 0.5,
    seasonality_amplitude: float = 20.0,
    seasonal_period: int = 12,
    noise_std: float = 5.0,
    multiplicative: bool = False,
    seed: int = 42
) -> pd.Series:
    """
    Generate a synthetic time series with controlled components.

    Parameters
    ----------
    n : int
        Number of observations.
    trend_slope : float
        Slope of the linear trend.
    seasonality_amplitude : float
        Amplitude of the seasonal component.
    seasonal_period : int
        Period length for seasonality.
    noise_std : float
        Standard deviation of the noise.
    multiplicative : bool
        If True, use multiplicative composition.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.Series
        Synthetic time series.
    """
    np.random.seed(seed)
    t = np.arange(n)
    dates = pd.date_range(start="2015-01", periods=n, freq="MS")

    trend = 100 + trend_slope * t
    seasonality = seasonality_amplitude * np.sin(2 * np.pi * t / seasonal_period)
    noise = np.random.normal(0, noise_std, n)

    if multiplicative:
        # Scale components so multiplication makes sense
        season_mult = 1 + (seasonality / 100)
        noise_mult = 1 + (noise / 200)
        values = trend * season_mult * noise_mult
    else:
        values = trend + seasonality + noise

    series = pd.Series(values, index=dates, name="Synthetic")
    return series


# ─────────────────────────────────────────────
# 2. DECOMPOSITION FUNCTIONS
# ─────────────────────────────────────────────

def classical_decompose(
    series: pd.Series,
    model: Literal["additive", "multiplicative"] = "additive",
    period: Optional[int] = None
):
    """
    Apply classical seasonal decomposition.

    Parameters
    ----------
    series : pd.Series
        The time series to decompose.
    model : str
        'additive' or 'multiplicative'.
    period : int, optional
        Seasonal period. Inferred from frequency if None.

    Returns
    -------
    DecomposeResult object with .trend, .seasonal, .resid, .observed
    """
    if series.isnull().any():
        raise ValueError(
            "Series contains NaN values. Impute missing values before decomposition."
        )
    if model == "multiplicative" and (series <= 0).any():
        raise ValueError(
            "Multiplicative decomposition requires strictly positive values."
        )

    kwargs = {"model": model}
    if period is not None:
        kwargs["period"] = period

    result = seasonal_decompose(series, **kwargs)
    return result


def stl_decompose(
    series: pd.Series,
    period: int = 12,
    seasonal: int = 7,
    robust: bool = True
):
    """
    Apply STL (Seasonal-Trend decomposition using LOESS).

    STL is more robust to outliers and handles changing seasonality.

    Parameters
    ----------
    series : pd.Series
        The time series.
    period : int
        Length of seasonal cycle.
    seasonal : int
        Smoothness of seasonal component (must be odd, >= 7).
    robust : bool
        If True, use robust fitting (downweights outliers).

    Returns
    -------
    STLForecast result with .trend, .seasonal, .resid
    """
    if series.isnull().any():
        raise ValueError("Series contains NaN values.")

    stl = STL(series, period=period, seasonal=seasonal, robust=robust)
    result = stl.fit()
    return result


# ─────────────────────────────────────────────
# 3. COMPONENT ANALYSIS UTILITIES
# ─────────────────────────────────────────────

def compute_component_strength(trend: pd.Series, seasonal: pd.Series, resid: pd.Series) -> dict:
    """
    Compute the strength of trend and seasonality (Wang et al. 2006).

    Strength of Trend:   F_T = max(0, 1 - Var(R) / Var(T + R))
    Strength of Season:  F_S = max(0, 1 - Var(R) / Var(S + R))

    Values near 1 → strong component; near 0 → weak component.
    """
    var_resid = np.var(resid.dropna())
    
    trend_strength = max(0, 1 - var_resid / np.var((trend + resid).dropna()))
    seasonal_strength = max(0, 1 - var_resid / np.var((seasonal + resid).dropna()))

    return {
        "trend_strength": round(trend_strength, 4),
        "seasonal_strength": round(seasonal_strength, 4),
        "noise_ratio": round(var_resid / np.var(trend.dropna() + seasonal.dropna() + resid.dropna()), 4)
    }


def suggest_decomposition_model(series: pd.Series, period: int = 12) -> str:
    """
    Heuristically suggest additive vs multiplicative decomposition.

    Strategy: Compare coefficient of variation of seasonal subseries.
    If CV grows with trend level → multiplicative; else → additive.
    """
    if (series <= 0).any():
        return "additive"  # multiplicative impossible with non-positive values

    # Seasonal subseries means
    n = len(series)
    groups = [series.iloc[i::period].values for i in range(period)]
    group_means = [np.mean(g) for g in groups]
    group_stds = [np.std(g) for g in groups]

    # Correlation between mean and std across seasonal groups
    corr = np.corrcoef(group_means, group_stds)[0, 1]

    if corr > 0.7:
        return "multiplicative"
    else:
        return "additive"


# ─────────────────────────────────────────────
# 4. VISUALIZATION
# ─────────────────────────────────────────────

def plot_decomposition(result, title: str = "Time Series Decomposition", figsize: Tuple = (14, 10)):
    """
    Plot the four panels: Observed, Trend, Seasonal, Residual.

    Parameters
    ----------
    result : DecomposeResult or STL result
        Output from classical_decompose or stl_decompose.
    title : str
        Plot title.
    figsize : tuple
        Figure size.
    """
    fig = plt.figure(figsize=figsize)
    fig.suptitle(title, fontsize=16, fontweight="bold", y=1.01)

    gs = gridspec.GridSpec(4, 1, hspace=0.5)
    colors = ["#2563EB", "#10B981", "#F59E0B", "#EF4444"]
    labels = ["Observed", "Trend", "Seasonal", "Residual"]
    data = [result.observed, result.trend, result.seasonal, result.resid]

    for i, (ax_data, color, label) in enumerate(zip(data, colors, labels)):
        ax = fig.add_subplot(gs[i])
        ax.plot(ax_data, color=color, linewidth=1.5, label=label)
        if label == "Residual":
            ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_ylabel(label, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig


def plot_component_comparison(
    additive_result,
    multiplicative_result,
    figsize: Tuple = (16, 8)
):
    """Side-by-side comparison of additive vs multiplicative decomposition."""
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle("Additive vs Multiplicative Decomposition", fontsize=15, fontweight="bold")

    for col, (result, label) in enumerate(
        zip([additive_result, multiplicative_result], ["Additive", "Multiplicative"])
    ):
        axes[0, col].plot(result.trend, color="#2563EB")
        axes[0, col].set_title(f"{label} — Trend", fontweight="bold")
        axes[0, col].grid(True, alpha=0.3)

        axes[1, col].plot(result.seasonal, color="#10B981")
        axes[1, col].set_title(f"{label} — Seasonal", fontweight="bold")
        axes[1, col].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# 5. MAIN DEMO
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  TIME SERIES DECOMPOSITION DEMO")
    print("=" * 60)

    # --- Load Data ---
    series = load_airpassengers()
    print(f"\n📊 Dataset: AirPassengers")
    print(f"   Shape:  {series.shape}")
    print(f"   Period: {series.index[0].date()} → {series.index[-1].date()}")
    print(f"   Range:  {series.min():.1f} – {series.max():.1f}")

    # --- Suggest Model ---
    suggestion = suggest_decomposition_model(series, period=12)
    print(f"\n💡 Suggested decomposition model: {suggestion.upper()}")

    # --- Classical Decomposition ---
    print("\n🔧 Running classical decomposition (multiplicative)...")
    result = classical_decompose(series, model="multiplicative", period=12)

    # --- Component Strength ---
    strengths = compute_component_strength(result.trend, result.seasonal, result.resid)
    print(f"\n📐 Component Strengths:")
    print(f"   Trend Strength:    {strengths['trend_strength']:.4f}  (0=none, 1=very strong)")
    print(f"   Seasonal Strength: {strengths['seasonal_strength']:.4f}")
    print(f"   Noise Ratio:       {strengths['noise_ratio']:.4f}")

    # --- STL Decomposition ---
    print("\n🔧 Running STL decomposition (robust)...")
    stl_result = stl_decompose(series, period=12, robust=True)

    # --- Plot ---
    print("\n📊 Generating plots...")
    fig1 = plot_decomposition(result, title="AirPassengers — Multiplicative Decomposition")
    fig1.savefig("decomposition_classical.png", dpi=150, bbox_inches="tight")

    fig2 = plot_decomposition(stl_result, title="AirPassengers — STL Decomposition (Robust)")
    fig2.savefig("decomposition_stl.png", dpi=150, bbox_inches="tight")

    print("\n✅ Plots saved: decomposition_classical.png, decomposition_stl.png")

    # --- Synthetic Data Demo ---
    print("\n🧪 Generating synthetic series...")
    synth = generate_synthetic_series(n=120, multiplicative=False)
    synth_result = classical_decompose(synth, model="additive", period=12)
    fig3 = plot_decomposition(synth_result, title="Synthetic Additive Series — Decomposition")
    fig3.savefig("decomposition_synthetic.png", dpi=150, bbox_inches="tight")
    print("✅ Saved: decomposition_synthetic.png")

    print("\n" + "=" * 60)
    print("  DECOMPOSITION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
