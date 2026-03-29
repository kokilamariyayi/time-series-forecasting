# 🔧 Time Series Decomposition (Preprocessing)

Decomposition in preprocessing serves a different goal than in basics:
here we use it to **prepare data for modeling** by separating components.

---

## Use Cases in Preprocessing

### 1. Deseasonalization
Remove seasonal component, model remainder, re-add season:
```python
from statsmodels.tsa.seasonal import STL

stl = STL(series, period=12, robust=True).fit()
deseasoned = series - stl.seasonal   # additive
# ... model deseasoned series ...
# ... at forecast time: forecast_final = forecast_deseasoned + future_seasonal
```

### 2. Detrending
Remove trend for ARMA modeling:
```python
detrended = series - stl.trend
# Model detrended as ARMA ...
```

### 3. Creating Features from Components
For ML models:
```python
df["trend_component"]    = stl.trend
df["seasonal_component"] = stl.seasonal
df["residual_component"] = stl.resid
```

### 4. Outlier Detection via Residuals
STL residuals far from zero → potential outliers:
```python
threshold = 3 * stl.resid.std()
outliers  = stl.resid.abs() > threshold
```

---

## STL vs Classical Decomposition

| Property | Classical | STL |
|----------|-----------|-----|
| Handles changing seasonality | ❌ No | ✅ Yes |
| Robust to outliers | ❌ No | ✅ With robust=True |
| Even seasonal period | Requires double-centering | No restriction |
| Speed | Fast | Slightly slower |

**Recommendation**: Use STL in almost all cases.

---

## Code Reference
See `01_Time_Series_Basics/Components/implementation.py` for full decomposition code.
