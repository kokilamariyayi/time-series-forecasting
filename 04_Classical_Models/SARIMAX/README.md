# 🔧 SARIMAX — Seasonal ARIMA with Exogenous Variables

## 📌 Concept Explanation

SARIMAX is the most general classical time series model, combining:
- **Seasonal ARIMA** (for trend, seasonality, and autocorrelation)
- **Exogenous variables** (external predictors that help explain the target)

Use when you have additional information about factors that drive your series.

---

## 📐 Mathematical Formulation

```
SARIMAX(p,d,q)(P,D,Q)[m] with exogenous variables:

φ_p(B) Φ_P(B^m) (1-B)^d (1-B^m)^D  (Y_t - β'X_t)  =  θ_q(B) Θ_Q(B^m) ε_t

Where:
  X_t = row vector of exogenous variables at time t
  β   = regression coefficients (estimated jointly with ARIMA parameters)
  
The model first regresses Y on X, then models the residuals as SARIMA.
```

### Simple ARIMAX(1,1,1) Example:
```
Y_t - β₁X_{1,t} - β₂X_{2,t} = φ₁(Y_{t-1} - β₁X_{1,t-1} - β₂X_{2,t-1}) + ε_t + θ₁ε_{t-1}
```

---

## ✅ Assumptions

1. All SARIMA assumptions (stationarity of residuals after controlling for X)
2. Exogenous variables are **strictly exogenous** (not caused by Y)
3. Future values of X are **known at forecast time** (or must be forecasted separately)
4. Linear relationship between X and Y (after accounting for ARIMA structure)

---

## ✅ When to Use SARIMAX

- External variables are clearly causal drivers of the target
- Future X values are known (calendar events, planned promotions, scheduled releases)
- You want to capture both autocorrelation structure AND regression effects
- Transfer function modeling (how X affects Y with a lag)

## ❌ When NOT to Use SARIMAX

- X values in the future are unknown → introduces forecast-of-forecast uncertainty
- Too many exogenous variables → use ML models instead
- Non-linear interactions between X and Y → XGBoost, LSTM
- X and Y are mutually causing each other → use VAR

---

## 🌍 Real-World Applications

| Target (Y) | Exogenous (X) |
|-----------|--------------|
| Monthly sales | Price, promotion dummy, competitor actions |
| Electricity demand | Temperature, humidity, holidays |
| Hotel occupancy | Flight bookings, local events |
| Disease cases | Vaccination rate, mobility index |
| Crop yield | Rainfall, temperature, fertilizer use |

---

## ⚠️ The Forecasting Trap

> **Critical**: To forecast Y_t+h, you need X_t+h. If X is not known in the future, you must:
> 1. Forecast X separately, then use X_forecast in SARIMAX
> 2. Accept larger forecast uncertainty (two sources of error)
> 3. Use only lagged X values (which are known at forecast time)

Using lagged exogenous variables:
```python
# Use X lagged by 1 period — always available at forecast time
model = SARIMAX(y, exog=X.shift(1).dropna(), order=(1,1,1), seasonal_order=(1,1,1,12))
```

---

## 💻 Implementation

```python
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pandas as pd

# Fit
model = SARIMAX(
    endog=y_train,                    # Target series
    exog=X_train,                     # Exogenous variables (DataFrame or array)
    order=(p, d, q),
    seasonal_order=(P, D, Q, m),
    enforce_stationarity=False,
    enforce_invertibility=False
).fit(disp=False)

print(model.summary())

# Forecast (must supply future X values)
forecast = model.forecast(steps=h, exog=X_test)
```

---

## 📊 Advantages & Disadvantages

| ✅ Advantages | ❌ Disadvantages |
|--------------|----------------|
| Captures both autocorrelation and regression | Requires future X at forecast time |
| Formal statistical inference on X | Assumes linear effect of X |
| Most flexible classical univariate model | Model selection becomes complex |
| Handles intervention variables cleanly | Parameter count grows with features |
| Proper confidence intervals | Not suited for many features |
