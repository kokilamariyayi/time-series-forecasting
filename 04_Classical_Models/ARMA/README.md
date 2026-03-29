# 📊 ARMA — AutoRegressive Moving Average

## 📌 Concept Explanation

ARMA(p, q) combines both AR and MA components to model **stationary** time series. It's the natural combination when a series exhibits both autoregressive momentum and moving average shock effects.

ARMA is a special case of ARIMA where d=0 (no differencing needed — the series is already stationary).

---

## 📐 Mathematical Formulation

```
Y_t = c + φ₁Y_{t-1} + ... + φ_pY_{t-p} + ε_t + θ₁ε_{t-1} + ... + θ_qε_{t-q}

Compact form:
φ(B)Y_t = c + θ(B)ε_t

Where:
  φ(B) = 1 - φ₁B - ... - φ_pB^p   [AR polynomial]
  θ(B) = 1 + θ₁B + ... + θ_qB^q   [MA polynomial]
  ε_t  ~ WN(0, σ²)
```

### Stationarity and Invertibility:
- **Stationarity**: All roots of φ(B) = 0 lie outside the unit circle
- **Invertibility**: All roots of θ(B) = 0 lie outside the unit circle (ensures unique MA representation)

---

## 🔍 Identifying ARMA(p, q)

When **both ACF and PACF decay gradually** (neither cuts off sharply), this indicates ARMA structure:

| Pattern | Suggestion |
|---------|-----------|
| PACF cuts off at lag p, ACF decays | → AR(p) |
| ACF cuts off at lag q, PACF decays | → MA(q) |
| Both decay gradually | → ARMA(p, q) |

In practice, use AIC/BIC grid search over (p, q) pairs.

---

## ✅ When to Use ARMA

- Series is already **stationary** (no differencing needed)
- Both AR and MA patterns are present
- Financial returns, detrended economic series
- After removing trend/seasonality from data

## ❌ When NOT to Use ARMA

- Non-stationary data → use ARIMA (adds d > 0)
- Seasonal patterns → use SARIMA
- Very large p + q → overfitting risk; prefer ARIMA(p, 1, q) with smaller orders

---

## 💻 Quick Implementation

```python
from statsmodels.tsa.arima.model import ARIMA

# ARMA(p, q) = ARIMA(p, 0, q)
model = ARIMA(stationary_series, order=(p, 0, q)).fit()
print(model.summary())
forecast = model.forecast(steps=12)
```

---

## 🌍 Real-World Examples

| Series | Typical Order | Why |
|--------|--------------|-----|
| Stock log-returns | ARMA(1,1) | Short-term momentum + shock |
| Exchange rate changes | ARMA(1,0) or ARMA(1,1) | Mean-reverting |
| Interest rate spreads | ARMA(2,1) | Complex short-range structure |
