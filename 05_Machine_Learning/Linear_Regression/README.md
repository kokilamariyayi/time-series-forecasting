# 📏 Linear Regression for Time Series

## 📌 Concept Explanation

Linear Regression applied to time series treats forecasting as a **supervised regression problem**. Time-based features (trend index, calendar variables, lag values, Fourier terms) become the predictors, and the target is the series value at time t.

It is the simplest ML approach to time series and serves as an important baseline — if complex models don't beat linear regression with good features, they're not adding value.

---

## 📐 Mathematical Formulation

```
ŷ_t = β₀ + β₁x₁_t + β₂x₂_t + ... + β_k x_k_t + ε_t

Where:
  x₁_t ... x_k_t = time-based features (lags, calendar, Fourier terms)
  β₀ ... β_k     = learned regression coefficients
  ε_t             = residual error

Matrix form:
ŷ = Xβ    (OLS: β̂ = (X'X)⁻¹X'y)
```

### Trend Regression:
```
y_t = β₀ + β₁·t + ε_t                    (linear trend)
y_t = β₀ + β₁·t + β₂·t² + ε_t           (quadratic trend)
y_t = β₀ + β₁·log(t) + ε_t               (log trend)
```

### Seasonal Regression with Dummy Variables:
```
y_t = β₀ + β₁·t + Σ_{m=1}^{M-1} δ_m · D_{m,t} + ε_t

Where D_{m,t} = 1 if time t is in season m, 0 otherwise
```

### Seasonal Regression with Fourier Terms (preferred for many seasons):
```
y_t = β₀ + β₁·t + Σ_{k=1}^{K} [α_k·sin(2πkt/m) + γ_k·cos(2πkt/m)] + ε_t
```

---

## ✅ Assumptions (OLS)

1. **Linearity**: y is a linear function of features
2. **No multicollinearity**: Features are not perfectly correlated
3. **Homoskedasticity**: Constant error variance
4. **No autocorrelation in residuals**: (crucial for time series — often violated)
5. **Normality of residuals**: For inference; not required for prediction

---

## ✅ When to Use Linear Regression for Time Series

- Clear linear trend + known seasonality
- As a **baseline model** to beat with more complex approaches
- When interpretability of each feature's coefficient matters
- Small datasets where complex models overfit
- Capturing trend + seasonal structure before residual modeling (ARIMA on residuals)

## ❌ When NOT to Use

- Non-linear trend (exponential, logistic growth)
- Complex interaction effects between features
- When autocorrelation in residuals is strong (use ARIMA or add lag features)
- When the goal is to extract uncertain pattern from very noisy data

---

## 🌍 Real-World Use Cases

| Domain | Features Used |
|--------|--------------|
| Energy demand forecasting | Trend + hour/day Fourier + temperature |
| Long-term sales trend | Trend + seasonal dummies + promotions |
| Economic forecasting | Time index + lagged economic indicators |
| Demand planning | Trend + Fourier + events calendar |

---

## ⚡ Complexity

| Operation | Time | Space |
|-----------|------|-------|
| OLS fitting | O(n·k²) | O(k²) |
| Prediction | O(n·k) | O(k) |

Where k = number of features, n = observations.
Extremely fast even for large datasets.

---

## 📊 Advantages & Disadvantages

| ✅ Advantages | ❌ Disadvantages |
|--------------|----------------|
| Extremely fast | Assumes linearity |
| Highly interpretable coefficients | Poor at capturing complex non-linearity |
| No hyperparameter tuning needed | Sensitive to multicollinearity |
| Provides p-values and CI | Violates IID residuals assumption |
| Strong theoretical foundation | Needs careful feature engineering |
| Works well with Fourier features | Extrapolation can be poor |

---

## 💻 Quick Implementation

```python
from sklearn.linear_model import LinearRegression, Ridge
import numpy as np, pandas as pd

# Build features
t = np.arange(n)
X = np.column_stack([
    t,                                    # trend
    np.sin(2 * np.pi * t / 12),           # annual sin
    np.cos(2 * np.pi * t / 12),           # annual cos
    np.sin(2 * np.pi * t / 6),            # semi-annual sin
    np.cos(2 * np.pi * t / 6),            # semi-annual cos
])

model = Ridge(alpha=1.0)  # Ridge for regularization
model.fit(X_train, y_train)
preds = model.predict(X_test)
```
