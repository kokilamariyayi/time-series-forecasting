# 📊 Stationarity in Time Series

## 📌 Concept Explanation

A time series is **stationary** if its statistical properties remain **constant over time**:

| Property | Stationary | Non-Stationary |
|----------|-----------|----------------|
| Mean | Constant | Changes over time |
| Variance | Constant | Changes over time |
| Autocovariance | Depends only on lag | Depends on absolute time |

---

## 📐 Mathematical Intuition

### Strict Stationarity
For all t and k:
```
F(y_t1, y_t2, ..., y_tn) = F(y_t1+k, y_t2+k, ..., y_tn+k)
```
The joint distribution doesn't change with time shifts. (Rarely verified in practice.)

### Weak (Covariance) Stationarity
The conditions used in practice:
```
E[Y_t]          = μ         (constant mean)
Var[Y_t]        = σ²        (constant variance)
Cov[Y_t, Y_t+k] = γ(k)     (autocovariance depends only on lag k)
```

---

## 🧪 Statistical Tests

### 1. Augmented Dickey-Fuller (ADF) Test
- **H₀**: Unit root exists → series is **non-stationary**
- **H₁**: No unit root → series **is stationary**
- Reject H₀ when p-value < 0.05

```python
from statsmodels.tsa.stattools import adfuller
result = adfuller(series)
# result[1] is the p-value
```

### 2. KPSS Test
- **H₀**: Series is **stationary**
- **H₁**: Series is **non-stationary**
- Reject H₀ when p-value < 0.05

```python
from statsmodels.tsa.stattools import kpss
result = kpss(series, regression='c')
```

### 3. Phillips-Perron (PP) Test
Similar to ADF but more robust to heteroskedasticity.

---

## 🔄 Making a Series Stationary

| Technique | When to Use | Example |
|-----------|------------|---------|
| **Differencing** | Trend present | `y' = y_t - y_{t-1}` |
| **Seasonal Differencing** | Seasonality present | `y' = y_t - y_{t-m}` |
| **Log Transform** | Variance grows with level | `y' = log(y_t)` |
| **Box-Cox Transform** | General variance stabilization | `y' = (y^λ - 1) / λ` |

**Order of differencing (d)**: Number of times you difference to achieve stationarity.

---

## ✅ When to Check Stationarity

- Before fitting any classical model (AR, MA, ARMA, ARIMA)
- During model diagnostics
- After applying transformations (to verify they worked)

## ❌ When Stationarity is Less Critical

- Tree-based ML models (Random Forest, XGBoost) — they don't assume stationarity
- Deep learning models (LSTM, GRU) — can learn from non-stationary data
- Cointegrated series in multivariate settings

---

## 🌍 Real-World Examples

| Series | Type | Fix |
|--------|------|-----|
| Stock prices | Non-stationary (trend) | First difference (returns) |
| Inflation rate | Often stationary | Usually usable directly |
| GDP | Non-stationary | Log + difference |
| Temperature anomalies | Often stationary | Direct use |

---

## ⚠️ Edge Cases & Limitations

- **ADF and KPSS can disagree** → analyze carefully, use both
- **Overdifferencing** removes signal; use only as many differences as needed
- **Structural breaks** can make a stationary series appear non-stationary (use Zivot-Andrews test)
- Short series (<50 observations) → low statistical power; tests unreliable
