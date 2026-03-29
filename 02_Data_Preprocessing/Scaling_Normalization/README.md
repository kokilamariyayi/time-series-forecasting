# 📏 Scaling and Normalization for Time Series

## Why Scale?

Statistical models (ARIMA, Holt-Winters, SARIMA) do **not** require scaling — they work on raw values and return meaningful coefficients.

ML/DL models **do** require scaling:
- **LSTM/GRU/RNN**: gradients explode without normalization; tanh/sigmoid activations saturate
- **Linear Regression with regularization (Ridge/Lasso)**: penalty depends on feature scale
- **Distance-based models (KNN)**: dominated by large-scale features

---

## Scaling Methods

### MinMaxScaler — Map to [0, 1]
```
x_scaled = (x - min) / (max - min)
```
- Best for LSTM/GRU/RNN (bounded activations)
- Sensitive to outliers (min/max are pulled by outliers)

### StandardScaler — Zero mean, unit variance
```
x_scaled = (x - μ) / σ
```
- Best for linear models, XGBoost
- Not bounded — predicted values can go outside [0, 1]

### RobustScaler — Use median and IQR
```
x_scaled = (x - median) / IQR
```
- Best when data has many outliers
- More robust than MinMaxScaler

---

## ⚠️ Critical: Prevent Data Leakage

```python
# ✅ CORRECT — fit on train only
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train.values.reshape(-1, 1))
test_scaled  = scaler.transform(test.values.reshape(-1, 1))    # ← only transform!

# ❌ WRONG — leaks test statistics into training
scaler = MinMaxScaler()
all_scaled = scaler.fit_transform(all_data.values.reshape(-1, 1))  # NEVER DO THIS
```

---

## Inverse Transformation

Always invert scaling before computing metrics or producing outputs:

```python
# After prediction
pred_original_scale = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
mae = mean_absolute_error(test_original, pred_original_scale)
```

---

## Rule of Thumb

| Model Family | Scale? | Method |
|-------------|--------|--------|
| ARIMA, SARIMA, Holt-Winters | No | — |
| Linear Regression (with regularization) | Yes | StandardScaler |
| Random Forest, XGBoost | Optional | RobustScaler or none |
| LSTM, GRU, RNN | **Yes — required** | MinMaxScaler |
