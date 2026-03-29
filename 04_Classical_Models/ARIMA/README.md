# 🔮 ARIMA — AutoRegressive Integrated Moving Average

## 📌 Concept Explanation

ARIMA is the workhorse of classical time series forecasting. It combines three components:

| Component | Symbol | Description |
|-----------|--------|-------------|
| **AutoRegressive** | AR(p) | Linear combination of p past values |
| **Integrated** | I(d) | d-order differencing for stationarity |
| **Moving Average** | MA(q) | Linear combination of q past errors |

ARIMA(p, d, q) is the most general and flexible classical univariate model.

---

## 📐 Mathematical Formulation

### AR(p) Component:
```
y_t = φ₁y_{t-1} + φ₂y_{t-2} + ... + φ_p y_{t-p} + ε_t
```

### MA(q) Component:
```
y_t = ε_t + θ₁ε_{t-1} + θ₂ε_{t-2} + ... + θ_q ε_{t-q}
```

### ARIMA(p, d, q) — Compact Backshift Notation:
```
Φ(B)(1 - B)^d y_t = Θ(B) ε_t

Where:
  B    = backshift operator: B·y_t = y_{t-1}
  Φ(B) = 1 - φ₁B - φ₂B² - ... - φ_pB^p   [AR polynomial]
  Θ(B) = 1 + θ₁B + θ₂B² + ... + θ_qB^q   [MA polynomial]
  (1-B)^d = differencing operator
```

### Model Parameters:
- **p**: AR order — how many past values to use
- **d**: Integration order — how many times to difference
- **q**: MA order — how many past errors to use

---

## 🔍 Parameter Selection Guide

### Step 1: Determine d (differencing order)
```
Run ADF/KPSS test → difference until stationary → count differences = d
```

### Step 2: Determine p and q from ACF/PACF
```
ACF cuts off at lag q  → MA(q) component
PACF cuts off at lag p → AR(p) component
Both decay gradually   → ARMA(p, q) — try multiple combinations
```

### Step 3: Use Information Criteria
```
AIC = -2·log(L) + 2k         (Akaike)
BIC = -2·log(L) + k·log(n)   (Bayesian — penalizes more)

Lower is better. BIC prefers parsimonious models.
```

---

## ✅ Assumptions

1. **Stationarity** (after d differences)
2. **No autocorrelation in residuals** (check Ljung-Box test)
3. **Normally distributed residuals** (check Q-Q plot)
4. **Constant variance in residuals** (no heteroskedasticity)
5. **Univariate**: one series, no external predictors (use ARIMAX for that)

---

## ✅ When to Use ARIMA

- Univariate forecasting with clear AR or MA patterns
- Short to medium forecast horizons
- Series with trend but no clear seasonality
- When interpretability of coefficients matters
- Baseline model before trying complex approaches

## ❌ When NOT to Use ARIMA

- Strong seasonality → use SARIMA
- External predictors (exogenous variables) → use ARIMAX/SARIMAX
- Very long forecast horizons → uncertainty compounds rapidly
- Non-linear patterns → use ML/DL models
- Multiple related series → use VAR (Vector Autoregression)
- Very large datasets → too slow; use ML alternatives

---

## 🌍 Real-World Use Cases

| Domain | Use Case | Typical Order |
|--------|----------|---------------|
| Finance | Stock price changes (returns) | ARIMA(1,1,1) |
| Economics | GDP forecasting | ARIMA(2,1,0) |
| Energy | Electricity demand (hourly) | ARIMA(3,1,2) |
| Retail | Weekly sales (no seasonality) | ARIMA(1,1,1) |

---

## ⚡ Complexity Analysis

| Operation | Time Complexity | Space Complexity |
|-----------|----------------|-----------------|
| Model fitting | O(n × p × q) | O(n) |
| Forecasting | O(h × max(p,q)) | O(max(p,q)) |
| Grid search over (p,d,q) | O(P × D × Q × n) | O(n) |

Where h = forecast horizon, P/D/Q = search space sizes.

---

## 🔄 Step-by-Step Workflow

```
1. Visualize the series (plot, decompose)
2. Test stationarity (ADF/KPSS)
3. Apply transformations if needed (log, diff)
4. Plot ACF and PACF to identify p, q
5. Fit candidate ARIMA models
6. Compare using AIC/BIC
7. Diagnose residuals:
   a. Plot residuals — should be random noise
   b. ACF of residuals — no significant spikes
   c. Ljung-Box test — fail to reject (no autocorrelation)
   d. Q-Q plot — residuals approximately normal
8. Forecast with confidence intervals
9. Evaluate on held-out test set (MAE, RMSE, MAPE)
```

---

## 📊 Advantages & Disadvantages

| Advantages | Disadvantages |
|-----------|--------------|
| Well-established statistical theory | Only univariate |
| Provides confidence intervals | Assumes linear relationships |
| Interpretable coefficients | Sensitive to outliers |
| Works well for short horizons | Needs sufficient data (>50 obs) |
| Auto-selection tools (auto_arima) | Computationally expensive for large p,q |
| Handles non-stationarity via d | Struggles with strong nonlinearity |

---

## ⚠️ Edge Cases & Limitations

- **Unit root in AR polynomial**: Model is non-invertible; avoid
- **Overfitting**: High p+q → fits noise; use BIC for model selection
- **Structural breaks**: ARIMA assumes stable parameters over time
- **Very short series** (< 30): Unreliable parameter estimates
- **Forecast uncertainty grows rapidly**: PI width increases with horizon
