# 🔧 08 — Feature Engineering for Time Series

## 📌 Why Feature Engineering Matters

Classical models (ARIMA, Holt-Winters) extract patterns automatically. ML models (XGBoost, Random Forest) need the temporal structure **manually encoded** as features. Good feature engineering often matters more than model choice.

---

## 📂 Feature Categories

### 1. Lag Features
Past values of the target used as predictors.
```python
y_{t-1}, y_{t-7}, y_{t-14}, y_{t-28}
```
- Informed by PACF: significant lags → use as features

### 2. Rolling Window Statistics
Capture local trend and volatility.
```python
rolling_mean_7 = mean(y_{t-7:t-1})
rolling_std_14 = std(y_{t-14:t-1})
rolling_max_28 = max(y_{t-28:t-1})
```

### 3. Expanding Window Statistics
Capture cumulative history.
```python
expanding_mean = mean(y_1, y_2, ..., y_{t-1})
```

### 4. Calendar Features
Capture calendar-driven seasonality.
```
hour, dayofweek, day, month, quarter, year
is_weekend, is_holiday, is_month_start, is_month_end
```

### 5. Cyclical Encoding
Encode periodic features with sin/cos to preserve circular structure.
```python
sin(2π × month / 12), cos(2π × month / 12)
sin(2π × dayofweek / 7), cos(2π × dayofweek / 7)
```
Why: Month 12 and month 1 are adjacent — raw integer encoding misses this.

### 6. Fourier Terms
Encode complex seasonality at multiple harmonics.
```python
for k in [1, 2, 3]:
    sin(2π × k × t / period)
    cos(2π × k × t / period)
```

### 7. Trend Features
Simple numerical time index.
```python
t, t², log(t)
```

### 8. Domain-Specific Features
- **Finance**: RSI, MACD, Bollinger Bands, volume ratios
- **Retail**: Promotion flag, price, competitor sales
- **Energy**: Temperature, humidity, day type
- **Web**: Marketing spend, content releases

---

## ⚠️ Critical Rules

| Rule | Why It Matters |
|------|---------------|
| Always shift lag features by 1 | Avoid target leakage |
| Fit scaler on train only | Prevent test leakage |
| Use time-ordered CV | Rolling features are sequential |
| Don't use future rolling stats | That's data leakage |

---

## 📁 Files

| File | Description |
|------|-------------|
| `feature_engineering.py` | Complete feature builder + RandomForest demo |
| `README.md` | This file |
