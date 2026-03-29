# 📊 MA — Moving Average Model

## 📌 Concept Explanation

An **MA(q)** model expresses the current observation as a **weighted linear combination of q past forecast errors (innovations)**, plus the current error. It models the impact of random shocks that decay over q periods.

> ⚠️ Important distinction: The "Moving Average" model is **completely different** from moving average smoothing (like SMA). The MA model is about past *errors*, not past *values*.

---

## 📐 Mathematical Formulation

```
Y_t = μ + ε_t + θ₁ε_{t-1} + θ₂ε_{t-2} + ... + θ_qε_{t-q}

Where:
  μ    = series mean (constant)
  θ_i  = MA coefficients (negative by some conventions)
  ε_t  ~ WN(0, σ²)  (white noise innovations)

Backshift form:
Y_t - μ = θ(B)ε_t    where θ(B) = 1 + θ₁B + ... + θ_qB^q
```

### Key Property — Finite Memory:
MA(q) has memory of exactly q periods. A shock at time t affects Y_t, Y_{t+1}, ..., Y_{t+q}, but nothing after that.

### Invertibility Condition:
All roots of θ(B) = 0 must lie outside the unit circle.
- MA(1): invertible if |θ₁| < 1

---

## 🔍 Identifying MA(q)

| Plot | Pattern |
|------|---------|
| **ACF** | **Sharp cutoff after lag q** ← key identifier |
| **PACF** | Decays gradually (exponential or oscillating) |

---

## ✅ When to Use MA

- ACF has significant spikes only at lags 1 through q, then drops to zero
- Series driven by transient shocks (e.g., one-time events that fade)
- After differencing reveals MA structure in residuals

## ❌ When NOT to Use MA

- ACF decays slowly → AR component needed, use ARMA or ARIMA
- Non-stationary series → difference first
- Very large q → prefer ARMA(p, q) with small p

---

## 🌍 Real-World Examples

| Series | Why MA Works |
|--------|-------------|
| Quality control data | Machine adjustments create temporary shocks |
| Economic shocks (after policy change) | One-time events fade over q periods |
| Weather anomalies | Temperature deviations from seasonal pattern |

---

## 💻 Quick Implementation

```python
from statsmodels.tsa.arima.model import ARIMA

# MA(q) = ARIMA(0, 0, q)
model = ARIMA(series, order=(0, 0, q)).fit()
print(model.summary())
forecast = model.forecast(steps=12)
```

---

## 🔬 MA vs AR: Key Differences

| Property | AR(p) | MA(q) |
|----------|-------|-------|
| Memory | Infinite (decays) | Finite (exactly q steps) |
| ACF pattern | Decays gradually | Cuts off at q |
| PACF pattern | Cuts off at p | Decays gradually |
| Shocks | Permanent (fades slowly) | Transient (fade after q steps) |
