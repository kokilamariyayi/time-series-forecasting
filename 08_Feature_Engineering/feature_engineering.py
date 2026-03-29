"""
Feature Engineering for Time Series
=====================================
Create powerful time-based and lag features for ML models.

Features covered:
- Calendar features (hour, day, month, weekday, quarter)
- Lag features
- Rolling window statistics
- Expanding window statistics
- Fourier terms (for seasonality)
- Target encoding for categorical time features
- Interaction features

Author: Time Series Repository
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. CALENDAR / TIME-BASED FEATURES
# ─────────────────────────────────────────────

def add_calendar_features(
    df: pd.DataFrame,
    date_col: Optional[str] = None,
    freq: str = "daily"
) -> pd.DataFrame:
    """
    Add calendar-based features from datetime index or column.

    Parameters
    ----------
    df : pd.DataFrame with DatetimeIndex or date column
    date_col : str, optional — column name if not using index
    freq : 'daily', 'hourly', 'monthly', 'weekly'

    Returns
    -------
    pd.DataFrame with additional calendar feature columns
    """
    df = df.copy()

    if date_col:
        dates = pd.to_datetime(df[date_col])
    else:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("DataFrame must have DatetimeIndex or specify date_col.")
        dates = df.index

    # Universal features
    df["year"] = dates.year
    df["month"] = dates.month
    df["quarter"] = dates.quarter
    df["month_sin"] = np.sin(2 * np.pi * dates.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * dates.month / 12)

    if freq in ("daily", "hourly"):
        df["dayofweek"] = dates.dayofweek          # 0=Mon, 6=Sun
        df["dayofyear"] = dates.dayofyear
        df["weekofyear"] = dates.isocalendar().week.astype(int)
        df["is_weekend"] = (dates.dayofweek >= 5).astype(int)
        df["is_month_start"] = dates.is_month_start.astype(int)
        df["is_month_end"] = dates.is_month_end.astype(int)
        df["is_quarter_start"] = dates.is_quarter_start.astype(int)
        df["is_quarter_end"] = dates.is_quarter_end.astype(int)

        # Cyclical encoding for day of week
        df["dow_sin"] = np.sin(2 * np.pi * dates.dayofweek / 7)
        df["dow_cos"] = np.cos(2 * np.pi * dates.dayofweek / 7)

    if freq == "hourly":
        df["hour"] = dates.hour
        df["hour_sin"] = np.sin(2 * np.pi * dates.hour / 24)
        df["hour_cos"] = np.cos(2 * np.pi * dates.hour / 24)
        df["is_business_hours"] = ((dates.hour >= 9) & (dates.hour <= 17) & (dates.dayofweek < 5)).astype(int)

    print(f"✅ Added {len([c for c in df.columns if c not in ['target']])} calendar features")
    return df


# ─────────────────────────────────────────────
# 2. LAG FEATURES
# ─────────────────────────────────────────────

def add_lag_features(
    df: pd.DataFrame,
    target_col: str,
    lags: List[int],
    drop_na: bool = False
) -> pd.DataFrame:
    """
    Add lag features (y_{t-k} for each k in lags).

    Parameters
    ----------
    df : pd.DataFrame
    target_col : str — name of the target variable
    lags : list of int — e.g. [1, 2, 3, 7, 14, 28]
    drop_na : bool — drop rows with NaN from lag creation

    Returns
    -------
    pd.DataFrame with lag columns added
    """
    df = df.copy()

    if target_col not in df.columns:
        raise ValueError(f"Column '{target_col}' not found in DataFrame.")

    for lag in lags:
        df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)

    if drop_na:
        df = df.dropna()

    print(f"✅ Added {len(lags)} lag features: lag_{min(lags)} ... lag_{max(lags)}")
    return df


# ─────────────────────────────────────────────
# 3. ROLLING WINDOW FEATURES
# ─────────────────────────────────────────────

def add_rolling_features(
    df: pd.DataFrame,
    target_col: str,
    windows: List[int] = [7, 14, 30],
    stats: List[str] = ["mean", "std", "min", "max"],
    drop_na: bool = False
) -> pd.DataFrame:
    """
    Add rolling window statistics.

    For each window size and statistic, adds:
    {target_col}_roll_{window}_{stat}

    Parameters
    ----------
    df : pd.DataFrame
    target_col : str
    windows : list of window sizes
    stats : subset of ['mean', 'std', 'min', 'max', 'median', 'skew', 'kurt']
    drop_na : bool

    Returns
    -------
    pd.DataFrame with rolling feature columns added
    """
    df = df.copy()
    stat_funcs = {
        "mean": "mean", "std": "std", "min": "min",
        "max": "max", "median": "median",
        "skew": "skew", "kurt": "kurt"
    }
    n_added = 0

    for window in windows:
        rolling = df[target_col].rolling(window=window, min_periods=1)
        for stat in stats:
            if stat not in stat_funcs:
                raise ValueError(f"Unknown stat: {stat}. Choose from {list(stat_funcs.keys())}")
            col_name = f"{target_col}_roll_{window}_{stat}"
            df[col_name] = getattr(rolling, stat_funcs[stat])()
            n_added += 1

    if drop_na:
        df = df.dropna()

    print(f"✅ Added {n_added} rolling features ({len(windows)} windows × {len(stats)} stats)")
    return df


# ─────────────────────────────────────────────
# 4. EXPANDING WINDOW FEATURES
# ─────────────────────────────────────────────

def add_expanding_features(
    df: pd.DataFrame,
    target_col: str,
    stats: List[str] = ["mean", "std"]
) -> pd.DataFrame:
    """
    Add expanding (cumulative) window statistics.

    These capture "all-time" history up to each point.

    Parameters
    ----------
    df : pd.DataFrame
    target_col : str
    stats : list of statistics to compute

    Returns
    -------
    pd.DataFrame with expanding feature columns
    """
    df = df.copy()
    stat_funcs = {
        "mean": "mean", "std": "std", "min": "min",
        "max": "max", "median": "median"
    }

    for stat in stats:
        if stat not in stat_funcs:
            raise ValueError(f"Unknown stat: {stat}")
        col_name = f"{target_col}_expanding_{stat}"
        df[col_name] = getattr(df[target_col].expanding(min_periods=1), stat_funcs[stat])()

    print(f"✅ Added {len(stats)} expanding window features")
    return df


# ─────────────────────────────────────────────
# 5. FOURIER TERMS (SEASONALITY ENCODING)
# ─────────────────────────────────────────────

def add_fourier_terms(
    df: pd.DataFrame,
    period: int,
    n_terms: int,
    time_col: Optional[str] = None
) -> pd.DataFrame:
    """
    Add Fourier series terms to encode seasonality.

    For each k in [1, n_terms]:
        sin(2π·k·t / period)
        cos(2π·k·t / period)

    Parameters
    ----------
    df : pd.DataFrame
    period : int — full cycle length (e.g. 52 for weekly, 12 for monthly)
    n_terms : int — number of Fourier pairs (more = finer seasonality)
    time_col : str, optional — integer time index column; uses range if None

    Returns
    -------
    pd.DataFrame with Fourier feature columns
    """
    df = df.copy()

    if time_col and time_col in df.columns:
        t = df[time_col].values
    else:
        t = np.arange(len(df))

    for k in range(1, n_terms + 1):
        df[f"fourier_sin_{k}"] = np.sin(2 * np.pi * k * t / period)
        df[f"fourier_cos_{k}"] = np.cos(2 * np.pi * k * t / period)

    print(f"✅ Added {2 * n_terms} Fourier terms (period={period}, K={n_terms})")
    return df


# ─────────────────────────────────────────────
# 6. TREND FEATURES
# ─────────────────────────────────────────────

def add_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add simple numeric time index and polynomial trend features."""
    df = df.copy()
    n = len(df)
    df["t"] = np.arange(n)
    df["t_squared"] = df["t"] ** 2
    df["t_cubed"] = df["t"] ** 3
    print("✅ Added trend features: t, t², t³")
    return df


# ─────────────────────────────────────────────
# 7. COMPREHENSIVE FEATURE BUILDER
# ─────────────────────────────────────────────

def build_features(
    series: pd.Series,
    target_name: str = "target",
    lags: List[int] = [1, 2, 3, 7, 14],
    rolling_windows: List[int] = [7, 14, 30],
    rolling_stats: List[str] = ["mean", "std"],
    fourier_period: Optional[int] = None,
    fourier_terms: int = 3,
    add_calendar: bool = True,
    freq: str = "daily"
) -> Tuple[pd.DataFrame, List[str]]:
    """
    End-to-end feature engineering pipeline for a time series.

    Parameters
    ----------
    series : pd.Series with DatetimeIndex
    target_name : str
    lags : list of lag values
    rolling_windows : list of window sizes
    rolling_stats : stats for rolling windows
    fourier_period : period for Fourier terms (None to skip)
    fourier_terms : number of Fourier pairs
    add_calendar : bool
    freq : 'daily', 'hourly', 'monthly', 'weekly'

    Returns
    -------
    (df_features, feature_columns)
    """
    df = pd.DataFrame({target_name: series})

    print("🔧 Building feature set...")

    if add_calendar:
        df = add_calendar_features(df, freq=freq)

    df = add_trend_features(df)
    df = add_lag_features(df, target_name, lags=lags)
    df = add_rolling_features(df, target_name, rolling_windows, rolling_stats)
    df = add_expanding_features(df, target_name)

    if fourier_period:
        df = add_fourier_terms(df, period=fourier_period, n_terms=fourier_terms)

    # Feature columns (exclude target)
    feature_cols = [c for c in df.columns if c != target_name]

    # Drop rows with NaNs (from lag creation)
    df = df.dropna()

    print(f"\n📊 Feature Summary:")
    print(f"   Total features  : {len(feature_cols)}")
    print(f"   Total samples   : {len(df)}")
    print(f"   Feature columns :\n   {feature_cols}")

    return df, feature_cols


# ─────────────────────────────────────────────
# 8. FEATURE IMPORTANCE VISUALIZATION
# ─────────────────────────────────────────────

def plot_feature_importance(
    importance: np.ndarray,
    feature_names: List[str],
    title: str = "Feature Importance",
    top_n: int = 20,
    figsize: tuple = (12, 8)
):
    """Bar chart of feature importances (e.g., from XGBoost/RF)."""
    idx = np.argsort(importance)[-top_n:]
    fig, ax = plt.subplots(figsize=figsize)

    import matplotlib.pyplot as plt
    bars = ax.barh(
        [feature_names[i] for i in idx],
        importance[idx],
        color="#2563EB",
        edgecolor="white"
    )
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance")
    ax.grid(True, alpha=0.3, axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# 9. MAIN DEMO
# ─────────────────────────────────────────────

def main():
    import matplotlib.pyplot as plt

    print("=" * 55)
    print("  FEATURE ENGINEERING DEMO")
    print("=" * 55)

    # Generate sample data
    np.random.seed(42)
    n = 400
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    trend = 0.1 * np.arange(n)
    season_weekly = 5 * np.sin(2 * np.pi * np.arange(n) / 7)
    season_yearly = 20 * np.sin(2 * np.pi * np.arange(n) / 365)
    noise = np.random.normal(0, 2, n)
    sales = pd.Series(100 + trend + season_weekly + season_yearly + noise, index=dates, name="sales")

    # Build features
    df_features, feat_cols = build_features(
        sales,
        target_name="sales",
        lags=[1, 2, 3, 7, 14, 28],
        rolling_windows=[7, 14, 28],
        rolling_stats=["mean", "std", "min", "max"],
        fourier_period=365,
        fourier_terms=3,
        add_calendar=True,
        freq="daily"
    )

    print(f"\n✅ Feature matrix shape: {df_features.shape}")
    print(df_features[feat_cols[:10]].head(3).to_string())

    # Quick ML demo with feature importance
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split

    X = df_features[feat_cols]
    y = df_features["sales"]

    # Time-ordered split
    split = int(0.8 * len(X))
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    mae_val = np.mean(np.abs(y_test.values - y_pred))
    print(f"\n📊 RandomForest MAE: {mae_val:.4f}")

    fig = plot_feature_importance(
        rf.feature_importances_,
        feat_cols,
        title="Feature Importance — Random Forest on Sales Data",
        top_n=15
    )
    fig.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
    print("✅ Saved: feature_importance.png")

    print("=" * 55)


if __name__ == "__main__":
    main()
