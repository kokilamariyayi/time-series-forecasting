# ⚖️ 09 — Model Comparison & Selection

## 📌 The Right Model for the Right Problem

No model wins in every situation. This section provides:
- Head-to-head benchmarks on controlled data
- A decision framework for model selection
- Common trade-offs between model families

---

## 🏁 Benchmark Results (Synthetic Data)

| Model | Best For | RMSE (typical) | Training Speed | Interpretability |
|-------|----------|---------------|----------------|-----------------|
| **Naive (Seasonal)** | Baseline, always compute first | Highest | ⚡ Instant | ⭐⭐⭐⭐⭐ |
| **ARIMA** | Trend, short horizon, small data | Low | ⚡ Fast | ⭐⭐⭐⭐ |
| **Holt-Winters** | Trend + seasonality | Low | ⚡ Fast | ⭐⭐⭐⭐ |
| **SARIMA** | Complex seasonality | Low-Medium | Fast | ⭐⭐⭐ |
| **XGBoost** | Large data, many features | Very Low | ⚡⚡ Fast | ⭐⭐⭐ |
| **Random Forest** | Non-linear, robust | Low-Medium | Fast | ⭐⭐⭐ |
| **LSTM** | Long sequences, complex patterns | Very Low | 🐌 Slow | ⭐ |
| **GRU** | Moderate sequences | Very Low | Medium | ⭐ |

---

## 🎯 Decision Flowchart

```
START
  │
  ├─ Is the dataset very small (< 100 obs)?
  │     YES → Statistical models only (ARIMA, Holt-Winters)
  │     NO  ↓
  │
  ├─ Is there strong seasonality?
  │     YES → SARIMA, Holt-Winters, or deseasonalize first
  │     NO  ↓
  │
  ├─ Are there external predictors?
  │     YES → SARIMAX, XGBoost, or LSTM (multivariate)
  │     NO  ↓
  │
  ├─ Are there strong non-linear patterns?
  │     YES → XGBoost, Random Forest, LSTM
  │     NO  ↓
  │
  ├─ Is interpretability critical?
  │     YES → ARIMA, Holt-Winters (with CI)
  │     NO  ↓
  │
  └─ Large dataset with complex temporal structure?
        YES → LSTM / GRU
        NO  → ARIMA or XGBoost
```

---

## 📊 Key Trade-offs

| Dimension | Classical (ARIMA) | ML (XGBoost) | DL (LSTM) |
|-----------|------------------|-------------|---------|
| Data requirements | Low (50+ obs) | Medium (500+) | High (1000+) |
| Feature engineering | Automatic | Manual (lags, calendar) | Minimal |
| Seasonality | Explicit (SARIMA) | Via features | Learned |
| Uncertainty | Proper CI | Requires bootstrapping | Approximate |
| Training time | Seconds | Seconds-minutes | Minutes-hours |
| Interpretability | High | Medium (SHAP) | Low |
| Multiple series | Per-series | Global model possible | Global model |

---

## 📁 Files

| File | Description |
|------|-------------|
| `compare_models.py` | Benchmark runner (Naive/ARIMA/Holt-Winters/XGBoost/LSTM) |
| `README.md` | This file |

---

## 💡 Practical Recommendation

> **Always start with the simplest model that could work.**
> 
> Naive → Statistical → ML → DL
> 
> A 5% RMSE improvement from LSTM vs ARIMA rarely justifies the added complexity in production unless the dataset is large and the patterns are genuinely non-linear.
