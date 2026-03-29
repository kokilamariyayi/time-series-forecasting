# 🌲 XGBoost for Time Series Forecasting

## 📌 Concept Explanation

XGBoost (eXtreme Gradient Boosting) is a powerful ensemble method that builds an additive model of **decision trees** sequentially. Each tree corrects the residual errors of the previous ensemble.

Applied to time series: XGBoost does not natively understand time — you must **engineer temporal features** (lags, rolling stats, calendar) to give it temporal awareness. The model then treats forecasting as a **supervised regression problem**.

---

## 📐 Mathematical Formulation

### Gradient Boosting Framework:
```
ŷ_i^(t) = ŷ_i^(t-1) + f_t(x_i)

Where f_t is the t-th tree that minimizes:
L^(t) = Σ l(y_i, ŷ_i^(t-1) + f_t(x_i)) + Ω(f_t)

Objective per tree:
L_tilde ≈ Σ[g_i · f_t(x_i) + (1/2)h_i · f_t(x_i)²] + Ω(f_t)

Where:
  g_i = ∂l/∂ŷ^(t-1)   (first-order gradient)
  h_i = ∂²l/∂ŷ²^(t-1) (second-order gradient = Hessian)
  Ω(f) = γT + (λ/2)||w||²  (regularization: T=leaves, w=weights)
```

### For Time Series:
```
ŷ_{t+h} = f(y_{t-1}, y_{t-2}, ..., y_{t-p}, month_t, dow_t, roll_mean_t, ...)
```

---

## 🏗️ Feature Engineering for XGBoost

XGBoost needs explicit temporal features:

| Feature Type | Examples |
|-------------|----------|
| **Lag features** | y_{t-1}, y_{t-7}, y_{t-14}, y_{t-28} |
| **Rolling stats** | mean(t-7:t), std(t-14:t), max(t-30:t) |
| **Calendar** | month, dayofweek, quarter, is_weekend |
| **Expanding stats** | cumulative mean, cumulative max |
| **Fourier terms** | sin/cos for seasonality encoding |
| **Trend** | t, t², log(t) |

---

## 🔑 Key Hyperparameters

| Parameter | Description | Typical Range |
|-----------|-------------|--------------|
| `n_estimators` | Number of trees | 100–2000 |
| `max_depth` | Tree depth | 3–8 |
| `learning_rate` | Shrinkage (η) | 0.01–0.3 |
| `subsample` | Row sampling ratio | 0.6–1.0 |
| `colsample_bytree` | Feature sampling | 0.6–1.0 |
| `reg_alpha` | L1 regularization | 0–1 |
| `reg_lambda` | L2 regularization | 0–5 |
| `min_child_weight` | Min hessian sum per leaf | 1–10 |

---

## ✅ When to Use XGBoost for Time Series

- **Large datasets** (> 1000 observations)
- **Many features** (lag features + calendar + exogenous)
- **Non-linear patterns** that ARIMA can't capture
- **Multiple related series** (cross-series learning)
- **When feature importance is needed** (interpretable which lags matter)
- **Fast training and inference required**

## ❌ When NOT to Use XGBoost

- Very short series (< 100 observations) → overfits easily
- When prediction intervals are needed (XGBoost doesn't provide them natively)
- When model simplicity and interpretability are paramount
- When the series has very few lags that matter (AR(1) might suffice)
- Extrapolation far beyond training range → trees can't extrapolate

---

## 🌍 Real-World Use Cases

| Domain | Why XGBoost Works |
|--------|------------------|
| Retail sales forecasting | Many products, promotional features, holidays |
| Energy load forecasting | Temperature features, hour/day patterns |
| Financial trading signals | Technical indicators as lag features |
| Web traffic prediction | Marketing spend, content release features |
| Demand planning | External factors (weather, events) |

---

## ⚡ Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Training (one tree) | O(n × d × log n) | O(n × d) |
| Full training | O(T × n × d × log n) | O(T × n × d) |
| Prediction (one sample) | O(T × depth) | O(T) |
| Cross-validation | O(k × T × n × d × log n) | O(n × d) |

Where T = trees, d = features, n = samples.

---

## 📊 Advantages vs Disadvantages

| ✅ Advantages | ❌ Disadvantages |
|--------------|----------------|
| Handles mixed feature types | Requires manual feature engineering |
| Robust to outliers | No native uncertainty quantification |
| Built-in regularization | Cannot extrapolate beyond training range |
| Fast with GPU support | Hyperparameter tuning needed |
| Feature importance available | Ignores temporal ordering internally |
| Works with missing values | Memory-intensive for large feature sets |
| No stationarity required | |

---

## 🔄 Step-by-Step Workflow

```
1. Create lag features (domain knowledge + PACF guidance)
2. Add rolling window statistics
3. Add calendar features
4. Handle missing values from lag creation (drop or impute)
5. Time-ordered train/val/test split (NEVER random)
6. Hyperparameter tuning (TimeSeriesSplit CV)
7. Fit XGBoost on training set
8. Predict on test set
9. Inverse-transform if scaled
10. Evaluate: MAE, RMSE, MAPE
11. Inspect feature importances
```

---

## ⚠️ Critical: Walk-Forward Validation

XGBoost must be validated with **time-series cross-validation**, not random k-fold:

```python
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)
for train_idx, val_idx in tscv.split(X):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    # ... fit and evaluate
```

---

## ⚠️ Edge Cases & Limitations

- **Data leakage**: Never use future values as features — always shift lags correctly
- **Extrapolation**: Trees predict within training value ranges — poor at forecasting unprecedented values
- **Multi-step forecasting**: Use either direct (one model per horizon) or recursive (use predictions as next lag) strategy
- **Concept drift**: Retrain regularly as patterns shift
