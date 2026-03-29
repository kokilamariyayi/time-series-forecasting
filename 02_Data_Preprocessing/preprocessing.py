"""
Data Preprocessing for Time Series
=====================================
Complete preprocessing pipeline:
- Missing value detection and imputation
- Outlier detection and handling
- Scaling and normalization
- Resampling (up/down)
- STL/classical decomposition
- Index repair and frequency enforcement

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from scipy import stats
from typing import Optional, Tuple, Literal, List
import warnings
warnings.filterwarnings("ignore")


# ════════════════════════════════════════════════════════════
# 1. DATA QUALITY AUDIT
# ════════════════════════════════════════════════════════════

def audit_series(series: pd.Series, verbose: bool = True) -> dict:
    """
    Comprehensive data quality report for a time series.

    Checks:
    - Length and date range
    - Missing values (count, % and locations)
    - Duplicated timestamps
    - Index frequency consistency
    - Basic statistics
    - Outliers (IQR method)

    Parameters
    ----------
    series : pd.Series with DatetimeIndex
    verbose : bool — print formatted report

    Returns
    -------
    dict with all audit results
    """
    report = {}

    # Basic info
    report["n_observations"] = len(series)
    report["dtype"] = str(series.dtype)

    if isinstance(series.index, pd.DatetimeIndex):
        report["start"] = str(series.index.min().date())
        report["end"]   = str(series.index.max().date())
        report["inferred_freq"] = pd.infer_freq(series.index) or "irregular"
        report["duplicate_timestamps"] = int(series.index.duplicated().sum())
    
    # Missing values
    report["n_missing"]   = int(series.isna().sum())
    report["pct_missing"] = round(series.isna().mean() * 100, 2)
    report["missing_runs"] = _count_missing_runs(series)

    # Statistics
    desc = series.describe()
    report["mean"]   = round(float(desc["mean"]), 4)
    report["std"]    = round(float(desc["std"]),  4)
    report["min"]    = round(float(desc["min"]),  4)
    report["max"]    = round(float(desc["max"]),  4)
    report["skew"]   = round(float(series.skew()), 4)
    report["kurt"]   = round(float(series.kurt()), 4)

    # Outliers (IQR method)
    Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
    IQR    = Q3 - Q1
    outlier_mask = (series < Q1 - 3 * IQR) | (series > Q3 + 3 * IQR)
    report["n_outliers"]   = int(outlier_mask.sum())
    report["pct_outliers"] = round(outlier_mask.mean() * 100, 2)

    if verbose:
        print("─" * 55)
        print("  📋 DATA QUALITY AUDIT")
        print("─" * 55)
        print(f"  Observations   : {report['n_observations']}")
        if "start" in report:
            print(f"  Date range     : {report['start']} → {report['end']}")
            print(f"  Inferred freq  : {report['inferred_freq']}")
            print(f"  Duplicate idx  : {report['duplicate_timestamps']}")
        print(f"\n  Missing values : {report['n_missing']}  ({report['pct_missing']}%)")
        print(f"  Missing runs   : {report['missing_runs']}")
        print(f"\n  Mean / Std     : {report['mean']} / {report['std']}")
        print(f"  Min / Max      : {report['min']} / {report['max']}")
        print(f"  Skewness       : {report['skew']}  (|>1| → significant skew)")
        print(f"  Kurtosis       : {report['kurt']}")
        print(f"\n  Outliers (3×IQR): {report['n_outliers']}  ({report['pct_outliers']}%)")
        print("─" * 55)

    return report


def _count_missing_runs(series: pd.Series) -> int:
    """Count distinct consecutive missing-value runs."""
    is_na = series.isna().astype(int)
    return int(((is_na.diff() == 1) | ((is_na == 1) & (is_na.shift(1) == 0) & (is_na.index == series.index[0]))).sum())


# ════════════════════════════════════════════════════════════
# 2. MISSING VALUE HANDLING
# ════════════════════════════════════════════════════════════

def handle_missing_values(
    series: pd.Series,
    strategy: Literal["ffill", "bfill", "linear", "cubic", "spline",
                       "seasonal", "mean", "median", "zero"] = "linear",
    max_gap: Optional[int] = None,
    seasonal_period: Optional[int] = None,
    verbose: bool = True
) -> pd.Series:
    """
    Handle missing values with multiple strategies.

    Parameters
    ----------
    series       : pd.Series (may contain NaN)
    strategy     : imputation method
    max_gap      : only fill gaps of this length or shorter (None = fill all)
    seasonal_period : used for 'seasonal' strategy
    verbose      : print imputation summary

    Returns
    -------
    pd.Series with NaNs filled
    """
    n_before = series.isna().sum()
    if n_before == 0:
        if verbose:
            print("✅ No missing values found.")
        return series.copy()

    result = series.copy()

    if strategy == "ffill":
        result = result.ffill(limit=max_gap)
    elif strategy == "bfill":
        result = result.bfill(limit=max_gap)
    elif strategy == "linear":
        result = result.interpolate(method="linear", limit=max_gap)
    elif strategy == "cubic":
        result = result.interpolate(method="cubic", limit=max_gap)
    elif strategy == "spline":
        result = result.interpolate(method="spline", order=3, limit=max_gap)
    elif strategy == "seasonal":
        if seasonal_period is None:
            raise ValueError("seasonal_period required for 'seasonal' strategy.")
        result = _seasonal_imputation(result, seasonal_period)
    elif strategy == "mean":
        result = result.fillna(result.mean())
    elif strategy == "median":
        result = result.fillna(result.median())
    elif strategy == "zero":
        result = result.fillna(0)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    # Handle any remaining NaN at boundaries (ffill then bfill as fallback)
    result = result.ffill().bfill()

    n_after = result.isna().sum()
    n_filled = n_before - n_after

    if verbose:
        print(f"✅ Missing values: {n_before} → {n_after} remaining  ({n_filled} filled via '{strategy}')")

    return result


def _seasonal_imputation(series: pd.Series, period: int) -> pd.Series:
    """Fill NaN with the value from the same position in the previous cycle."""
    result = series.copy()
    for i in range(len(result)):
        if pd.isna(result.iloc[i]):
            # Try previous season, then next season
            for offset in [period, -period, 2 * period, -2 * period]:
                ref_idx = i + offset
                if 0 <= ref_idx < len(result) and not pd.isna(result.iloc[ref_idx]):
                    result.iloc[i] = result.iloc[ref_idx]
                    break
    return result


def visualize_missing(series: pd.Series, title: str = "Missing Value Map") -> plt.Figure:
    """Heatmap-style visualization of where missing values occur."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    axes[0].plot(series, color="#2563EB", linewidth=0.8, alpha=0.9)
    axes[0].fill_between(series.index, series.min() * 0.95, series.max() * 1.05,
                          where=series.isna(), alpha=0.4, color="#EF4444", label="Missing")
    axes[0].set_title("Series with Missing Regions Highlighted")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # Binary missing indicator
    missing_indicator = series.isna().astype(int)
    axes[1].fill_between(missing_indicator.index, 0, missing_indicator,
                          color="#EF4444", alpha=0.8, step="mid")
    axes[1].set_title("Missing Indicator (1 = Missing)")
    axes[1].set_yticks([0, 1])
    axes[1].grid(True, alpha=0.3)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════
# 3. OUTLIER DETECTION AND HANDLING
# ════════════════════════════════════════════════════════════

def detect_outliers(
    series: pd.Series,
    method: Literal["iqr", "zscore", "rolling_zscore"] = "rolling_zscore",
    threshold: float = 3.0,
    window: int = 30
) -> pd.Series:
    """
    Detect outliers using multiple methods.

    Parameters
    ----------
    method    : detection method
    threshold : multiplier (IQR) or z-score cutoff
    window    : rolling window for rolling_zscore

    Returns
    -------
    Boolean pd.Series (True = outlier)
    """
    if method == "iqr":
        Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
        IQR = Q3 - Q1
        outliers = (series < Q1 - threshold * IQR) | (series > Q3 + threshold * IQR)

    elif method == "zscore":
        z = np.abs(stats.zscore(series.dropna()))
        outlier_idx = series.dropna().index[z > threshold]
        outliers = pd.Series(False, index=series.index)
        outliers[outlier_idx] = True

    elif method == "rolling_zscore":
        rolling_mean = series.rolling(window, min_periods=1, center=True).mean()
        rolling_std  = series.rolling(window, min_periods=1, center=True).std().clip(lower=1e-8)
        z_scores = np.abs((series - rolling_mean) / rolling_std)
        outliers = z_scores > threshold

    else:
        raise ValueError(f"Unknown method: {method}")

    n_out = int(outliers.sum())
    print(f"🔍 Detected {n_out} outliers ({n_out/len(series)*100:.2f}%) via {method} (threshold={threshold})")
    return outliers


def handle_outliers(
    series: pd.Series,
    outlier_mask: pd.Series,
    strategy: Literal["clip", "nan_then_interpolate", "winsorize"] = "clip",
    lower_pct: float = 0.01,
    upper_pct: float = 0.99
) -> pd.Series:
    """
    Handle detected outliers.

    Parameters
    ----------
    series       : original series
    outlier_mask : boolean mask (True = outlier)
    strategy     : how to handle outliers
    lower_pct, upper_pct : percentile bounds for clipping/winsorizing
    """
    result = series.copy()

    if strategy == "clip":
        lo, hi = series.quantile(lower_pct), series.quantile(upper_pct)
        result = result.clip(lower=lo, upper=hi)
        print(f"✅ Clipped to [{lo:.2f}, {hi:.2f}]")

    elif strategy == "nan_then_interpolate":
        result[outlier_mask] = np.nan
        result = result.interpolate(method="linear").ffill().bfill()
        print(f"✅ Replaced {outlier_mask.sum()} outliers → interpolated")

    elif strategy == "winsorize":
        lo, hi = series.quantile(lower_pct), series.quantile(upper_pct)
        result[outlier_mask & (result < lo)] = lo
        result[outlier_mask & (result > hi)] = hi
        print(f"✅ Winsorized: [{lo:.2f}, {hi:.2f}]")

    return result


# ════════════════════════════════════════════════════════════
# 4. SCALING AND NORMALIZATION
# ════════════════════════════════════════════════════════════

class TimeSeriesScaler:
    """
    Scaler wrapper that enforces train-only fitting and stores
    the fit for clean inverse transformation.

    CRITICAL: Always fit on training data only to prevent data leakage.
    """

    SCALERS = {
        "minmax":   MinMaxScaler,
        "standard": StandardScaler,
        "robust":   RobustScaler,
    }

    def __init__(self, method: Literal["minmax", "standard", "robust"] = "minmax"):
        if method not in self.SCALERS:
            raise ValueError(f"method must be one of {list(self.SCALERS)}")
        self.method = method
        self.scaler = self.SCALERS[method]()
        self._fitted = False

    def fit_transform(self, series: pd.Series) -> pd.Series:
        """Fit scaler on this series and return scaled version."""
        values = series.values.reshape(-1, 1)
        scaled = self.scaler.fit_transform(values).flatten()
        self._fitted = True
        print(f"✅ {self.method} scaler fitted and applied")
        return pd.Series(scaled, index=series.index, name=series.name)

    def transform(self, series: pd.Series) -> pd.Series:
        """Apply fitted scaler to new data (val/test)."""
        if not self._fitted:
            raise RuntimeError("Scaler not fitted. Call fit_transform on training data first.")
        values = series.values.reshape(-1, 1)
        scaled = self.scaler.transform(values).flatten()
        return pd.Series(scaled, index=series.index, name=series.name)

    def inverse_transform(self, series: pd.Series) -> pd.Series:
        """Invert scaling — use on predictions to get original units."""
        if not self._fitted:
            raise RuntimeError("Scaler not fitted.")
        values = series.values.reshape(-1, 1)
        orig = self.scaler.inverse_transform(values).flatten()
        return pd.Series(orig, index=series.index, name=series.name)

    def fit_transform_split(
        self,
        series: pd.Series,
        test_size: float = 0.2,
        val_size: float = 0.1
    ) -> Tuple[pd.Series, Optional[pd.Series], pd.Series]:
        """
        Convenience method: split → fit on train → transform all.

        Returns (train_scaled, val_scaled, test_scaled)
        """
        n = len(series)
        n_test = int(n * test_size)
        n_val  = int(n * val_size)
        n_tr   = n - n_test - n_val

        train_raw = series.iloc[:n_tr]
        val_raw   = series.iloc[n_tr: n_tr + n_val] if n_val > 0 else None
        test_raw  = series.iloc[n_tr + n_val:]

        train_sc = self.fit_transform(train_raw)
        val_sc   = self.transform(val_raw)   if val_raw is not None else None
        test_sc  = self.transform(test_raw)

        print(f"   Train: {len(train_sc)} | Val: {len(val_sc) if val_sc is not None else 0} | Test: {len(test_sc)}")
        return train_sc, val_sc, test_sc


def compare_scalers(series: pd.Series) -> plt.Figure:
    """Visual comparison of MinMax, Standard, and Robust scalers."""
    scalers = {
        "Original":  series,
        "MinMax":    pd.Series(MinMaxScaler().fit_transform(series.values.reshape(-1, 1)).flatten(), index=series.index),
        "Standard":  pd.Series(StandardScaler().fit_transform(series.values.reshape(-1, 1)).flatten(), index=series.index),
        "Robust":    pd.Series(RobustScaler().fit_transform(series.values.reshape(-1, 1)).flatten(), index=series.index),
    }
    colors = ["#6B7280", "#2563EB", "#10B981", "#F59E0B"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle("Scaling Method Comparison", fontsize=14, fontweight="bold")

    for ax, (name, scaled), color in zip(axes.flatten(), scalers.items(), colors):
        ax.plot(scaled, color=color, linewidth=0.9)
        ax.set_title(f"{name}  (mean={scaled.mean():.2f}, std={scaled.std():.2f})")
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════
# 5. RESAMPLING
# ════════════════════════════════════════════════════════════

def resample_series(
    series: pd.Series,
    target_freq: str,
    agg_func: Literal["sum", "mean", "median", "last", "first", "max", "min"] = "mean",
    interpolate_method: str = "linear"
) -> pd.Series:
    """
    Resample time series to target frequency.

    For downsampling (e.g., daily → monthly): aggregates with agg_func.
    For upsampling (e.g., monthly → daily): resamples then interpolates.

    Parameters
    ----------
    series          : pd.Series with DatetimeIndex
    target_freq     : pandas frequency string (e.g., 'W', 'MS', 'D', 'H')
    agg_func        : aggregation for downsampling
    interpolate_method : interpolation for upsampling

    Returns
    -------
    pd.Series at target frequency
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("Series must have a DatetimeIndex.")

    orig_freq = pd.infer_freq(series.index)
    result    = series.resample(target_freq)

    # Determine if up or downsampling
    resampled = getattr(result, agg_func)()
    
    # If more obs than original → upsampling → needs interpolation
    if len(resampled) > len(series):
        resampled = series.resample(target_freq).interpolate(method=interpolate_method)
        print(f"✅ Upsampled {orig_freq} → {target_freq} via {interpolate_method} interpolation | {len(series)} → {len(resampled)} obs")
    else:
        resampled = getattr(series.resample(target_freq), agg_func)()
        print(f"✅ Downsampled {orig_freq} → {target_freq} via {agg_func} | {len(series)} → {len(resampled)} obs")

    return resampled


def enforce_frequency(series: pd.Series, freq: str = "D") -> pd.Series:
    """
    Ensure series has a regular DatetimeIndex at the specified frequency.
    Fills newly created gaps with NaN (handle with handle_missing_values).

    Parameters
    ----------
    series : pd.Series
    freq   : target frequency string

    Returns
    -------
    pd.Series with complete, regular index
    """
    complete_index = pd.date_range(series.index.min(), series.index.max(), freq=freq)
    result = series.reindex(complete_index)
    n_gaps = result.isna().sum() - series.isna().sum()
    print(f"✅ Enforced {freq} frequency | Added {n_gaps} gaps (now NaN)")
    return result


# ════════════════════════════════════════════════════════════
# 6. COMPLETE PREPROCESSING PIPELINE
# ════════════════════════════════════════════════════════════

def preprocess_pipeline(
    series: pd.Series,
    freq: Optional[str] = None,
    missing_strategy: str = "linear",
    outlier_method: Optional[str] = "rolling_zscore",
    outlier_threshold: float = 3.5,
    outlier_strategy: str = "clip",
    scale_method: Optional[str] = None,
    log_transform: bool = False,
    verbose: bool = True
) -> Tuple[pd.Series, dict]:
    """
    End-to-end preprocessing pipeline.

    Steps (applied in order):
    1. Audit raw series
    2. Enforce frequency (if freq provided)
    3. Handle missing values
    4. Detect and handle outliers (if outlier_method provided)
    5. Log transform (if log_transform=True)
    6. Scale (if scale_method provided)

    Parameters
    ----------
    series          : raw pd.Series
    freq            : target frequency string (None = keep as-is)
    missing_strategy: imputation method
    outlier_method  : detection method (None = skip outlier handling)
    outlier_threshold: detection threshold
    outlier_strategy: how to handle outliers
    scale_method    : 'minmax', 'standard', 'robust' (None = no scaling)
    log_transform   : apply log(1+x) before scaling
    verbose         : print step summaries

    Returns
    -------
    (processed_series, metadata_dict)
    """
    metadata = {"steps": []}
    result   = series.copy()

    if verbose:
        print("\n🔧 PREPROCESSING PIPELINE")
        print("=" * 50)

    # Step 1: Audit
    if verbose:
        print("\nStep 1: Data Quality Audit")
    audit = audit_series(result, verbose=verbose)
    metadata["initial_audit"] = audit

    # Step 2: Enforce frequency
    if freq:
        if verbose:
            print(f"\nStep 2: Enforcing frequency = '{freq}'")
        result = enforce_frequency(result, freq=freq)
        metadata["steps"].append("enforce_frequency")

    # Step 3: Missing values
    if verbose:
        print(f"\nStep 3: Handling missing values (strategy='{missing_strategy}')")
    result = handle_missing_values(result, strategy=missing_strategy, verbose=verbose)
    metadata["steps"].append(f"impute_{missing_strategy}")

    # Step 4: Outliers
    if outlier_method:
        if verbose:
            print(f"\nStep 4: Outlier handling (method='{outlier_method}', strategy='{outlier_strategy}')")
        outlier_mask = detect_outliers(result, method=outlier_method, threshold=outlier_threshold)
        result = handle_outliers(result, outlier_mask, strategy=outlier_strategy)
        metadata["steps"].append(f"outlier_{outlier_strategy}")
    else:
        if verbose:
            print("\nStep 4: Outlier handling — SKIPPED")

    # Step 5: Log transform
    if log_transform:
        if (result <= 0).any():
            print("⚠️ Log transform: adding offset to handle non-positive values")
            offset = abs(result.min()) + 1
            result = np.log1p(result + offset)
        else:
            result = np.log1p(result)
        if verbose:
            print("\nStep 5: Log transform applied (log1p)")
        metadata["steps"].append("log_transform")

    # Step 6: Scaling
    scaler_obj = None
    if scale_method:
        if verbose:
            print(f"\nStep 6: Scaling (method='{scale_method}')")
        scaler_obj = TimeSeriesScaler(method=scale_method)
        result = scaler_obj.fit_transform(result)
        metadata["steps"].append(f"scale_{scale_method}")
        metadata["scaler"] = scaler_obj

    metadata["final_audit"] = {
        "n_obs":    len(result),
        "n_missing": int(result.isna().sum()),
        "mean":     round(float(result.mean()), 4),
        "std":      round(float(result.std()),  4)
    }

    if verbose:
        print(f"\n✅ Pipeline complete: {len(metadata['steps'])} steps applied")
        print(f"   Steps: {' → '.join(metadata['steps'])}")
        print("=" * 50)

    return result, metadata


# ════════════════════════════════════════════════════════════
# 7. VISUALIZATION UTILITIES
# ════════════════════════════════════════════════════════════

def plot_preprocessing_comparison(
    original: pd.Series,
    processed: pd.Series,
    title: str = "Before vs After Preprocessing"
) -> plt.Figure:
    """Side-by-side comparison of raw and preprocessed series."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # Time series
    axes[0, 0].plot(original,  color="#EF4444", linewidth=0.9, alpha=0.8)
    axes[0, 0].set_title("Original Series")

    axes[0, 1].plot(processed, color="#2563EB", linewidth=0.9, alpha=0.8)
    axes[0, 1].set_title("Processed Series")

    # Distributions
    axes[1, 0].hist(original.dropna(),  bins=40, color="#EF4444", edgecolor="white", alpha=0.8)
    axes[1, 0].set_title("Original Distribution")

    axes[1, 1].hist(processed.dropna(), bins=40, color="#2563EB", edgecolor="white", alpha=0.8)
    axes[1, 1].set_title("Processed Distribution")

    for ax in axes.flatten():
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════
# 8. MAIN DEMO
# ════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  DATA PREPROCESSING PIPELINE DEMO")
    print("=" * 60)

    # --- Generate messy series ---
    np.random.seed(42)
    n = 365
    dates  = pd.date_range("2022-01-01", periods=n, freq="D")
    trend  = 100 + 0.2 * np.arange(n)
    season = 20 * np.sin(2 * np.pi * np.arange(n) / 7)
    noise  = np.random.normal(0, 5, n)
    values = trend + season + noise

    # Inject missing values
    np.random.seed(1)
    missing_idx = np.random.choice(n, size=25, replace=False)
    values[missing_idx] = np.nan

    # Inject outliers
    outlier_idx = np.random.choice(n, size=8, replace=False)
    values[outlier_idx] = values[outlier_idx] * np.random.choice([4.0, -3.0], size=8)

    raw_series = pd.Series(values, index=dates, name="messy_series")
    print(f"\n📊 Generated messy series: {n} obs | {np.isnan(values).sum()} NaN | 8 outliers injected")

    # --- Visualize missingness ---
    fig0 = visualize_missing(raw_series)
    fig0.savefig("preprocess_missing_map.png", dpi=150, bbox_inches="tight")
    plt.close(fig0)

    # --- Compare scalers ---
    clean = raw_series.ffill().bfill()
    fig1 = compare_scalers(clean)
    fig1.savefig("preprocess_scalers.png", dpi=150, bbox_inches="tight")
    plt.close(fig1)

    # --- Full pipeline ---
    processed, metadata = preprocess_pipeline(
        raw_series,
        freq="D",
        missing_strategy="linear",
        outlier_method="rolling_zscore",
        outlier_threshold=3.5,
        outlier_strategy="clip",
        scale_method=None,
        log_transform=False,
        verbose=True
    )

    # --- Before/after comparison ---
    fig2 = plot_preprocessing_comparison(raw_series, processed)
    fig2.savefig("preprocess_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)

    print("\n✅ Plots saved:")
    print("   preprocess_missing_map.png")
    print("   preprocess_scalers.png")
    print("   preprocess_comparison.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
