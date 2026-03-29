# 📈 Autocorrelation: ACF & PACF

## 📌 Concept Explanation

**Autocorrelation** measures how a time series is correlated with its own past values (lags).

| Function | Full Name | Measures |
|----------|-----------|----------|
| **ACF** | AutoCorrelation Function | Correlation at lag k (includes indirect effects) |
| **PACF** | Partial AutoCorrelation Function | Direct correlation at lag k (removes shorter-lag effects) |

---

## 📐 Mathematical Intuition

### ACF at lag k:
```
ρ(k) = Cov(Y_t, Y_{t-k}) / Var(Y_t)
     = γ(k) / γ(0)

Where γ(k) = E[(Y_t - μ)(Y_{t-k} - μ)]
```

### PACF at lag k:
Correlation between Y_t and Y_{t-k} **after removing the linear dependence** on Y_{t-1}, ..., Y_{t-k+1}.

Computed via the Yule-Walker equations.

---

## 🔑 How to Read ACF/PACF Plots

The **blue shaded region** is the confidence band (95%). Spikes outside it are statistically significant.

### Identifying AR, MA orders:

| Model | ACF Pattern | PACF Pattern |
|-------|-------------|--------------|
| **AR(p)** | Decays gradually (exponential or oscillating) | Cuts off sharply after lag p |
| **MA(q)** | Cuts off sharply after lag q | Decays gradually |
| **ARMA(p,q)** | Decays gradually | Decays gradually |
| **White Noise** | No significant lags | No significant lags |
| **Random Walk** | Slow, linear decay | Spike only at lag 1 |

---

## ✅ When to Use

- Identifying model orders before fitting ARIMA
- Verifying residuals are white noise (post-model check)
- Detecting seasonality (spikes at multiples of seasonal period)
- Feature selection for ML models (which lags to include)

## ❌ When ACF/PACF is Insufficient

- Non-stationary series → transform first, then compute ACF
- Complex seasonal patterns → use auto_arima or spectral analysis
- Very short series → unreliable estimates

---

## 🌍 Real-World Interpretation Examples

| Series | ACF Pattern | Meaning |
|--------|-------------|---------|
| Monthly sales | Spikes at 12, 24, 36 | Annual seasonality |
| Stock returns | No significant spikes | Near random walk |
| Temperature | Gradual decay | Strong AR structure |
| Moving average data | Cuts off at q | MA(q) process |

---

## ⚡ Complexity

| Operation | Time | Space |
|-----------|------|-------|
| ACF computation | O(n × max_lag) | O(max_lag) |
| PACF (Yule-Walker) | O(max_lag²) | O(max_lag²) |

---

## ⚠️ Edge Cases

- **Seasonality hides AR/MA structure**: Always check at multiple seasonal frequencies
- **Near-unit-root processes**: ACF decays very slowly, may be confused with non-stationarity
- **Negative autocorrelations**: Indicate overdifferencing
