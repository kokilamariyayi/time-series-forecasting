# 📊 AR — AutoRegressive Model

## 📌 Concept Explanation

An **AR(p)** model predicts future values as a **weighted linear combination of p past values** plus white noise. It assumes that the current value "regresses" on its own past — hence "AutoRegressive."

Think of it as: *the past determines the present.*

---

## 📐 Mathematical Formulation

```
Y_t = c + φ₁Y_{t-1} + φ₂Y_{t-2} + ... + φ_p Y_{t-p} + ε_t

Where:
  c    = intercept (drift term)
  φ_i  = AR coefficients (to be estimated)
  p    = order (how many past lags)
  ε_t  ~ WN(0, σ²)  (white noise)
```

### Compact Backshift Notation:
```
φ(B) · Y_t = c + ε_t

Where φ(B) = 1 - φ₁B - φ₂B² - ... - φ_pB^p
      B·Y_t = Y_{t-1}  (backshift operator)
```

### Stationarity Condition:
All roots of `φ(z) = 0` must lie **strictly outside** the unit circle in the complex plane.
- AR(1): Stationary if and only if |φ₁| < 1
- AR(2): φ₁ + φ₂ < 1, φ₂ - φ₁ < 1, -1 < φ₂ < 1

---

## 🔍 Identifying AR Order (p)

| Plot | Pattern | Conclusion |
|------|---------|-----------|
| **PACF** | Cuts off sharply after lag p | → AR(p) |
| **ACF** | Decays gradually (exponential or oscillating) | → Confirms AR |

### Special AR(1) Cases:
```
φ₁ > 0  → Positive autocorrelation, momentum (ACF decays exponentially)
φ₁ < 0  → Alternating pattern (ACF oscillates)
φ₁ = 1  → Random walk (non-stationary!)
```

---

## ✅ Assumptions

1. **Stationarity**: Series must be stationary (all roots outside unit circle)
2. **White noise residuals**: ε_t ~ iid(0, σ²) — no autocorrelation in errors
3. **Linearity**: Y_t is a linear function of past values
4. **Finite variance**: Var(Y_t) = σ² is constant

---

## ✅ When to Use AR

- **Short-term forecasting** where momentum matters (today ~ yesterday)
- PACF cuts off sharply after lag p
- Stationary series with clear autoregressive structure
- Financial returns, sensor readings, temperature data
- When interpretability of lag coefficients is needed

## ❌ When NOT to Use AR

- Non-stationary series (unit root present) → Use ARIMA with d > 0
- Strong seasonality → Use SARIMA
- External predictors exist → Use ARIMAX or ML models
- Long-range non-linear patterns → Use LSTM
- Short series (< 30 observations) → Parameter estimates unreliable

---

## 🌍 Real-World Use Cases

| Domain | Series | Why AR Works |
|--------|--------|-------------|
| Finance | Stock returns | Mean-reverting behavior |
| Meteorology | Temperature | Physical inertia in atmosphere |
| Economics | Interest rates | Policy persistence |
| Engineering | Vibration sensors | Physical momentum |
| Energy | Load (hourly) | Demand persistence |

---

## ⚡ Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| OLS estimation | O(n·p²) | O(p²) |
| Yule-Walker estimation | O(p²) | O(p²) |
| Forecasting h steps | O(h·p) | O(p) |
| Order selection (AIC up to P_max) | O(P_max · n · p) | O(n) |

---

## 📊 Advantages & Disadvantages

| ✅ Advantages | ❌ Disadvantages |
|--------------|----------------|
| Simple, interpretable | Only captures linear dependence |
| Computationally efficient | Requires stationarity |
| Strong theoretical basis | Poor for long forecast horizons |
| Confidence intervals available | Sensitive to order selection |
| Foundation for ARIMA | Cannot model MA component alone |

---

## 🔄 Step-by-Step Workflow

```
1. Plot the series → visual inspection
2. Test stationarity (ADF/KPSS) → difference if needed
3. Plot PACF → identify candidate p values
4. Fit AR(p) for candidate orders
5. Select p by AIC or BIC (lower = better)
6. Check residuals:
   ✓ Plot residuals (should be random)
   ✓ ACF of residuals (no significant spikes)
   ✓ Ljung-Box test (fail to reject H0)
7. Forecast and compute CI
8. Evaluate on test set (MAE, RMSE)
```

---

## ⚠️ Edge Cases & Limitations

- **Near-unit-root**: φ₁ ≈ 0.99 → series is borderline non-stationary; be careful
- **Overdifferencing**: If you difference too much, you may introduce unnecessary MA structure
- **Order selection sensitivity**: AIC and BIC can disagree; prefer parsimony (BIC)
- **Explosive process**: |φ₁| > 1 → series grows without bound; not useful
