# 📈 Exponential Smoothing (SES & Double ES)

## 📌 Concept Explanation

Exponential smoothing improves on simple moving averages by giving **exponentially decreasing weights** to older observations. More recent observations carry more weight.

---

## 📐 Simple Exponential Smoothing (SES)

For series **without trend or seasonality**:

```
Level update:
L_t = α·Y_t + (1 - α)·L_{t-1}

Expanding: L_t = α·Y_t + α(1-α)·Y_{t-1} + α(1-α)²·Y_{t-2} + ...

Weight of observation k periods ago: α·(1-α)^k   (decays exponentially)
```

**h-step forecast** (flat):
```
F_{t+h} = L_t     (all horizons have the same forecast)
```

### Parameter α:
| α | Behavior |
|---|---------|
| Close to 1 | Fast adaptation, follows recent data closely |
| Close to 0 | Slow adaptation, heavily smoothed |
| Optimal | Minimize SSE using numerical optimization |

---

## 📐 Double Exponential Smoothing (Holt's Method)

For series **with trend but no seasonality**:

```
Level:   L_t = α·Y_t + (1 - α)·(L_{t-1} + b_{t-1})
Trend:   b_t = β·(L_t - L_{t-1}) + (1 - β)·b_{t-1}

h-step forecast:
F_{t+h} = L_t + h·b_t
```

**Damped Trend** (for long horizons):
```
F_{t+h} = L_t + (φ + φ² + ... + φ^h)·b_t    (φ < 1 dampens the trend)
```
Damped trend often outperforms undamped for h > 6 steps.

---

## ✅ When to Use

| Method | Series Type |
|--------|------------|
| SES | Stationary (no trend, no season) |
| Double ES (Holt) | Has trend, no seasonality |
| Triple ES (Holt-Winters) | Has trend + seasonality |

---

## 💻 Quick Implementation

```python
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, ExponentialSmoothing

# SES
ses = SimpleExpSmoothing(train, initialization_method="estimated").fit(optimized=True)
ses_forecast = ses.forecast(12)

# Holt (Double ES)
holt = ExponentialSmoothing(train, trend="add", initialization_method="estimated").fit(optimized=True)
holt_forecast = holt.forecast(12)

# Holt with damped trend
holt_damped = ExponentialSmoothing(train, trend="add", damped_trend=True).fit(optimized=True)
```

---

## 🌍 Real-World Use Cases

| Series | Best Method |
|--------|------------|
| Inventory demand (flat) | SES |
| Long-term product sales | Holt (trend) |
| Short-term demand (bumpy) | SES with high α |
| Economic indicator with growth | Holt with damped trend |
