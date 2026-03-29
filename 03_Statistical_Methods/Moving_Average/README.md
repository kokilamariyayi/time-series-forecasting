# 📉 Moving Average — Smoothing Methods

## 📌 Concept Explanation

Moving averages **smooth** a time series by averaging over a sliding window, reducing noise and revealing the underlying trend. These are statistical tools — not forecasting models in themselves — but they form the foundation of Exponential Smoothing and the MA component in ARIMA.

> ⚠️ Note: "Moving Average smoother" ≠ "MA model" in ARIMA. They are conceptually different.

---

## 📐 Types of Moving Averages

### 1. Simple Moving Average (SMA)
```
SMA_k(t) = (1/k) × Σ_{i=0}^{k-1} Y_{t-i}

= (Y_t + Y_{t-1} + ... + Y_{t-k+1}) / k
```
All k observations get equal weight 1/k.

### 2. Weighted Moving Average (WMA)
```
WMA_k(t) = Σ_{i=0}^{k-1} w_i × Y_{t-i}    where Σw_i = 1
```
Typically w_i = (k-i) / Σ(k-i), giving more weight to recent values.

### 3. Cumulative Moving Average (CMA)
```
CMA(t) = (Y_1 + Y_2 + ... + Y_t) / t
```
Uses all available history up to t.

### 4. Centered Moving Average (for decomposition)
```
CMA_k(t) = (1/k) × Σ_{i=-(k-1)/2}^{(k-1)/2} Y_{t+i}
```
Centers the window — requires future values. Only for decomposition, not forecasting.

---

## ✅ When to Use

- **Trend visualization**: Smooth out noise to see the underlying direction
- **Deseasonalization**: Use CMA to remove seasonality before modeling
- **Simple baseline forecast**: Next forecast = last MA value (naive smoothed baseline)
- **Technical analysis**: SMA/EMA in financial data

## ❌ Limitations

- **Lag effect**: SMA always lags behind the actual series (introduces delay)
- **Not a true forecast model**: Cannot extrapolate beyond the window
- **Edge effects**: No estimate at the beginning/end of the window

---

## 🌍 Real-World Uses

| Application | Type | Window |
|-------------|------|--------|
| Stock trend | SMA(50), SMA(200) | 50/200 days |
| Economic indicators | SMA | 3–12 months |
| Decomposition | CMA | m (seasonal period) |
| Quality control | SMA | Process window |
