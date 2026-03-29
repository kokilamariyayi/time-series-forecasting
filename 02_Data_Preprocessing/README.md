# 🧹 02 — Data Preprocessing & Transformation

> Real-world time series data is messy. Learn to clean, transform, and prepare it before any modeling.

---

## 📂 Topics

| Folder | What You'll Learn |
|--------|------------------|
| `Missing_Values/` | Imputation strategies (forward fill, interpolation, MICE) |
| `Scaling_Normalization/` | MinMax, StandardScaler, RobustScaler for ML/DL models |
| `Decomposition/` | STL, classical decomposition, deseasonalization |
| `Resampling/` | Upsampling, downsampling, aggregation strategies |

---

## 🔑 The Preprocessing Checklist

```
Before modeling any time series, always:

□ 1. Check for missing values (gaps in the index or NaN values)
□ 2. Check for duplicates in the time index
□ 3. Ensure the time index is sorted and has consistent frequency
□ 4. Check for and handle outliers
□ 5. Decompose to understand trend/seasonality/noise
□ 6. Test stationarity (ADF/KPSS)
□ 7. Scale if using ML/DL models (fit on train, apply to test)
□ 8. Verify no data leakage in your feature pipeline
```

---

## ⚠️ Common Pitfalls

| Pitfall | Consequence | Fix |
|---------|------------|-----|
| Fitting scaler on full data | Data leakage → inflated metrics | Fit scaler on train only |
| Forward-filling long gaps (> 7 days) | Artificially stable series | Use interpolation or flag as missing |
| Not checking index continuity | Hidden gaps break rolling features | `df.asfreq()` + inspect |
| Random train-test split | Future data leaks into training | Always use time-ordered split |
| Forgetting to invert transforms | Metrics computed on wrong scale | Keep scaler object; always inverse |

---

## 🔗 Order of Operations

```
Raw Data
  ↓
Handle missing values
  ↓
Remove/flag outliers
  ↓
Ensure consistent frequency (resampling)
  ↓
Apply transformations (log, Box-Cox)
  ↓
Scale for ML/DL (fit on train only)
  ↓
Create features (lags, rolling stats)
  ↓
Split: train / val / test (time-ordered)
  ↓
Model
```
