# 🤖 05 — Machine Learning for Time Series

> Tree-based and regression models that treat forecasting as supervised learning, with explicit feature engineering.

---

## 📂 Models in This Section

| Model | Algorithm | Best For |
|-------|-----------|---------|
| `Linear_Regression/` | OLS / Ridge / Lasso | Trend + seasonal structure, baselines |
| `Random_Forest/` | Bagged decision trees | Robust, non-linear, low tuning |
| `XGBoost/` | Gradient boosted trees | Best accuracy, feature-rich datasets |

---

## 🔑 The Core Paradigm Shift

Classical models (ARIMA, Holt-Winters) treat time series as a **statistical process**.

ML models treat it as a **supervised learning problem**:
```
y_t = f(y_{t-1}, y_{t-2}, ..., month_t, day_t, promotion_t, ...)

Where f is learned from (X, y) pairs
```

This means **feature engineering is mandatory** — the model has no implicit awareness of time.

---

## 🏗️ Feature Engineering Hierarchy

```
Lag features          → Most important (direct autoregression)
Rolling statistics    → Capture local trend & volatility
Calendar features     → Encode seasonality explicitly
Domain features       → Promotions, weather, events
Fourier terms         → Smooth, continuous seasonality encoding
```

---

## ⚡ ML vs Classical Comparison

| Property | ARIMA | ML (XGBoost/RF) |
|----------|-------|-----------------|
| Data needed | 50+ obs | 500+ obs |
| Feature engineering | Automatic | Manual (lags, calendar) |
| Non-linearity | No | Yes |
| Seasonality | Explicit (SARIMA) | Via features |
| Uncertainty (PI) | Proper CI | Bootstrap / quantile |
| Training time | Seconds | Seconds–minutes |
| Interpretability | High | Medium (SHAP) |
| Multiple features | No (SARIMAX limited) | Yes, easily |

---

## ⚠️ Critical Rules for ML on Time Series

1. **Never use random k-fold CV** — always `TimeSeriesSplit`
2. **Shift lag features** — `lag_1 = y.shift(1)`, not `y.shift(0)` (leakage!)
3. **Fit scalers on train only** — `scaler.fit(X_train)` then `.transform(X_test)`
4. **Time-ordered train/test split** — older data trains, newer data tests
5. **Compute rolling stats on past-only data** — `.shift(1).rolling(k).mean()`
