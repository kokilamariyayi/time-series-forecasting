# 🕳️ Handling Missing Values in Time Series

## Types of Missingness
- **MCAR**: Missing Completely At Random — safe to impute or drop
- **MAR**: Missing At Random — impute with caution  
- **MNAR**: Missing Not At Random — systematic bias; hardest to handle

## Strategies

| Method | When | Code |
|--------|------|------|
| Forward fill | Short gaps, autocorrelated data | `df.ffill()` |
| Backward fill | Short gaps at series start | `df.bfill()` |
| Linear interpolation | Gradual changes | `df.interpolate(method='linear')` |
| Spline interpolation | Smooth curves | `df.interpolate(method='cubic')` |
| Seasonal interpolation | Seasonal data | `df.interpolate(method='time')` |
| Mean/median imputation | Simple baseline | `df.fillna(df.mean())` |

## Rules
- Never forward-fill gaps > 1 seasonal period (e.g., 7 days for daily data)
- Always visualize missingness patterns before choosing strategy
- Log imputed values for auditing
- For ML models: consider adding a binary `was_imputed` flag feature

## Quick Implementation

```python
import pandas as pd
import numpy as np

# Check for missing values
print(series.isna().sum())
print(series.isna().mean() * 100, "% missing")

# Visualize gaps
missing_idx = series.isna()
print(series[missing_idx])

# Imputation options
series_ffill = series.ffill()                           # forward fill
series_interp = series.interpolate(method="linear")     # linear interpolation
series_seasonal = series.interpolate(method="time")     # time-aware interpolation

# Verify no NaNs remain
assert series_interp.isna().sum() == 0, "Still has NaNs!"
```
