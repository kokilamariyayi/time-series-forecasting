# ⚡ Quick-Start Guide & Cheatsheet

This file is your **one-page reference** for the entire repository.
Bookmark it. Run snippets directly.

---

## 🚀 Installation

```bash
pip install numpy pandas matplotlib seaborn statsmodels scikit-learn xgboost
pip install tensorflow          # or: pip install torch
pip install yfinance pmdarima   # optional: real data + auto-ARIMA
```

---

## 📐 The Universal Forecasting Template

```python
import pandas as pd
import numpy as np
from utils import train_test_split_ts, evaluate, plot_forecast

# 1. Load your data
series = pd.read_csv("data.csv", index_col=0, parse_dates=True).squeeze()

# 2. Split (time-ordered, NEVER random)
train, test = train_test_split_ts(series, test_size=0.2)

# 3. Fit your model (swap this block)
from statsmodels.tsa.arima.model import ARIMA
fit = ARIMA(train, order=(1,1,1)).fit()

# 4. Forecast
fc  = fit.get_forecast(len(test))
pred_mean  = fc.predicted_mean
pred_lower = fc.conf_int().iloc[:,0]
pred_upper = fc.conf_int().iloc[:,1]

# 5. Evaluate
metrics = evaluate(test.values, pred_mean.values, train=train.values, label="ARIMA")

# 6. Plot
fig = plot_forecast(train, test, pred_mean, pred_lower, pred_upper, model_name="ARIMA")
fig.savefig("forecast.png", dpi=150)
```

---

## 🔑 Model One-Liners

### ARIMA
```python
from statsmodels.tsa.arima.model import ARIMA
fit = ARIMA(train, order=(p,d,q)).fit()
fc  = fit.forecast(steps=h)
```

### SARIMA
```python
from statsmodels.tsa.statespace.sarimax import SARIMAX
fit = SARIMAX(train, order=(p,d,q), seasonal_order=(P,D,Q,m)).fit(disp=False)
fc  = fit.forecast(steps=h)
```

### Holt-Winters
```python
from statsmodels.tsa.holtwinters import ExponentialSmoothing
fit = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=12).fit()
fc  = fit.forecast(h)
```

### Auto-ARIMA (pmdarima)
```python
import pmdarima as pm
model = pm.auto_arima(train, seasonal=True, m=12, stepwise=True)
fc    = model.predict(n_periods=h)
```

### XGBoost
```python
import xgboost as xgb
from 08_Feature_Engineering.feature_engineering import build_features

df, feat_cols = build_features(series, lags=[1,7,14,28])
X, y = df[feat_cols], df["target"]
# Time-split...
model = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05)
model.fit(X_train, y_train)
preds = model.predict(X_test)
```

### LSTM (TensorFlow)
```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from sklearn.preprocessing import MinMaxScaler

# Scale → sequences → build → train → inverse-transform
# See 06_Deep_Learning/LSTM/implementation.py for full pipeline
```

---

## 📊 Stationarity Checklist

```python
from statsmodels.tsa.stattools import adfuller, kpss

# ADF: H0 = non-stationary  → want p < 0.05
adf_p = adfuller(series)[1]

# KPSS: H0 = stationary     → want p > 0.05
kpss_p = kpss(series, regression='c')[1]

print(f"ADF p={adf_p:.4f}  KPSS p={kpss_p:.4f}")
```

| ADF | KPSS | Conclusion |
|-----|------|-----------|
| p<0.05 | p>0.05 | ✅ Strongly stationary |
| p<0.05 | p<0.05 | ⚠️ Trend-stationary |
| p>0.05 | p>0.05 | ⚠️ Difference-stationary |
| p>0.05 | p<0.05 | ❌ Non-stationary — difference |

---

## 📈 ACF/PACF → ARIMA Order Guide

```
PACF cuts off at lag p, ACF decays  → AR(p)
ACF cuts off at lag q, PACF decays  → MA(q)
Both decay gradually                → ARMA(p,q)
Series is non-stationary            → add d=1 to get ARIMA
Clear spikes at lags m,2m,3m        → add seasonal terms P,D,Q[m]
```

---

## 📏 Metric Quick Reference

| Metric | Formula | Scale-free | Zero-safe | Penalizes outliers |
|--------|---------|-----------|-----------|---------------------|
| MAE    | mean(\|e\|)    | ❌ | ✅ | Less |
| RMSE   | √mean(e²)     | ❌ | ✅ | More |
| MAPE   | mean(\|e\|/y)×100 | ✅ | ❌ | Less |
| SMAPE  | mean(2\|e\|/(y+ŷ))×100 | ✅ | Partial | Less |
| MASE   | MAE/MAE_naive | ✅ | ✅ | Less |

---

## 🎯 Model Selection Decision Tree

```
Data < 100 obs?             → Statistical only (ARIMA, Holt-Winters)
Has strong seasonality?     → SARIMA, Holt-Winters, or STL+ARIMA
Has external predictors?    → SARIMAX, XGBoost, LSTM (multivariate)
Non-linear patterns?        → XGBoost, Random Forest, LSTM
Long sequences (>100)?      → LSTM or GRU
Interpretability critical?  → ARIMA, Holt-Winters
Fast, good baseline?        → Seasonal Naive, then ARIMA
```

---

## ⚠️ Golden Rules

```
1. ALWAYS use time-ordered train/test split
2. NEVER fit scaler on full data — fit on train only
3. ALWAYS establish a naive baseline first
4. ALWAYS check residuals after fitting classical models
5. ALWAYS inverse-transform before computing metrics
6. NEVER use random k-fold CV for time series
7. ALWAYS check stationarity before fitting ARIMA/SARIMA
```
