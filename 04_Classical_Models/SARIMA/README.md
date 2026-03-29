# 🌊 SARIMA — Seasonal ARIMA

## 📌 Concept Explanation

SARIMA (Seasonal AutoRegressive Integrated Moving Average) extends ARIMA to model **periodic seasonal patterns** explicitly. It is one of the most powerful and widely used statistical forecasting models.

**Full notation: SARIMA(p, d, q)(P, D, Q)[m]**

| Parameter | Meaning |
|-----------|---------|
| p | Non-seasonal AR order |
| d | Non-seasonal differencing order |
| q | Non-seasonal MA order |
| P | Seasonal AR order |
| D | Seasonal differencing order |
| Q | Seasonal MA order |
| m | Seasonal period (e.g., 12 for monthly, 4 for quarterly, 7 for daily) |

---

## 📐 Mathematical Formulation

```
Seasonal ARIMA in backshift notation:

Φ_P(B^m) · φ_p(B) · ∇^d · ∇_m^D · Y_t  =  Θ_Q(B^m) · θ_q(B) · ε_t

Where:
  φ_p(B)  = 1 - φ₁B - ... - φ_pB^p          [Non-seasonal AR]
  Φ_P(B^m) = 1 - Φ₁B^m - ... - Φ_PB^{Pm}    [Seasonal AR]
  θ_q(B)  = 1 + θ₁B + ... + θ_qB^q           [Non-seasonal MA]
  Θ_Q(B^m) = 1 + Θ₁B^m + ... + Θ_QB^{Qm}    [Seasonal MA]
  ∇^d      = (1-B)^d                           [Non-seasonal differencing]
  ∇_m^D   = (1-B^m)^D                          [Seasonal differencing]
  ε_t      ~ WN(0, σ²)
```

### Worked Example: SARIMA(1,1,1)(1,1,1)[12]
```
(1 - φ₁B)(1 - Φ₁B¹²)(1-B)(1-B¹²)Y_t = (1 + θ₁B)(1 + Θ₁B¹²)ε_t
```

---

## 🔍 ACF/PACF Patterns for Seasonal Models

| Pattern | Location | Suggests |
|---------|----------|---------|
| Spikes at lags m, 2m, 3m... | ACF | Seasonal MA (SMA) or non-stationarity |
| Spikes at lags m, 2m, 3m... | PACF | Seasonal AR (SAR) |
| Slow decay at seasonal lags | ACF | Seasonal differencing needed (D=1) |

### Box-Jenkins Seasonal Identification Steps:
```
1. Plot series — look for repeating seasonal pattern
2. Apply regular differencing (d) until non-seasonal trend removed
3. Apply seasonal differencing (D) until seasonal pattern removed
4. From ACF/PACF at non-seasonal lags → p, q
5. From ACF/PACF at seasonal lags (m, 2m, ...) → P, Q
6. Fit multiple candidates and compare AIC/BIC
```

---

## ✅ Assumptions

1. Series is stationary after d regular and D seasonal differences
2. Residuals are white noise (check Ljung-Box)
3. Residuals are normally distributed
4. No structural breaks in the seasonal pattern
5. Seasonal period m is fixed and known

---

## ✅ When to Use SARIMA

- Series with **clear, stable seasonality** (retail, energy, weather, tourism)
- Univariate forecasting — no external variables
- Medium-length series (at least 2–3 full seasonal cycles)
- Interpretable statistical model required
- Short-to-medium forecast horizons (up to 1–2 seasonal cycles ahead)

## ❌ When NOT to Use SARIMA

- **Multiple seasonalities** (daily + weekly + annual) → Use TBATS, Prophet, or STL+ARIMA
- Very short series (< 2 seasonal cycles) → Parameters poorly estimated
- Strong non-linear patterns → Use ML/DL models
- External predictors needed → Use SARIMAX
- Very long-range forecasts (> 2 seasonal cycles) → Uncertainty too high

---

## 🌍 Real-World Use Cases

| Domain | Series | SARIMA Config |
|--------|--------|--------------|
| Retail | Monthly product sales | (1,1,1)(1,1,1)[12] |
| Energy | Monthly electricity demand | (0,1,1)(0,1,1)[12] |
| Tourism | International arrivals | (1,1,0)(1,1,0)[12] |
| Finance | Quarterly earnings | (0,1,1)(0,1,1)[4] |
| Transport | Daily passengers | (1,1,1)(1,1,1)[7] |

---

## ⚡ Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Model fitting | O(n × (p+P)²) | O(n) |
| Grid search over (p,d,q)(P,D,Q) | O(G × n) | O(n) |
| Forecasting h steps | O(h × max(p+P·m, q+Q·m)) | O(max(p,q,P,Q)) |

Where G = number of candidate models in grid search.

---

## 📊 Advantages & Disadvantages

| ✅ Advantages | ❌ Disadvantages |
|--------------|----------------|
| Explicitly models seasonality | Many parameters to tune (6 + m) |
| Strong statistical theory | Grid search can be slow |
| Confidence intervals available | Assumes fixed seasonal period |
| Handles both trend and season | Only univariate |
| Interpretable parameters | Sensitive to outliers |
| Competitive with complex models on classic tasks | Cannot model changing seasonality |

---

## 🔄 Step-by-Step Workflow

```
1. Plot and decompose the series
2. Identify seasonal period m (visual or ACF)
3. Apply seasonal differencing if needed (D=1)
4. Test stationarity on differenced series (ADF)
5. Apply regular differencing if needed (d=1)
6. Plot ACF/PACF of fully differenced series
7. Identify p, q from non-seasonal patterns
8. Identify P, Q from patterns at lags m, 2m, ...
9. Fit SARIMA candidates (grid search)
10. Select by AIC or BIC
11. Diagnose residuals (Ljung-Box, Q-Q plot)
12. Forecast and validate on test set
```

---

## ⚠️ Edge Cases & Limitations

- **Over-differencing**: If D=1 and d=1, model may become unstable — check for negative autocorrelation
- **Seasonal period too large**: Daily data with m=365 → very slow and parameter-heavy
- **Parameter proliferation**: Large p+q+P+Q → overfitting; prefer parsimonious models
- **Non-constant seasonality**: SARIMA assumes fixed amplitude; if amplitude grows → use multiplicative decomposition or log transform first
