# 🌳 Random Forest for Time Series Forecasting

## 📌 Concept Explanation

Random Forest is an **ensemble of decision trees** trained using bagging (bootstrap aggregation) and random feature subsets. Each tree votes independently; the ensemble averages predictions. Applied to time series, it requires lag/calendar features to model temporal patterns.

Compared to XGBoost: Random Forest trains trees in **parallel** (not sequentially), is more robust to hyperparameter choices, but generally slightly less accurate on structured tabular data.

---

## 📐 Mathematical Formulation

### Single Decision Tree:
```
f(x) = Σ_{m=1}^{M} c_m · 1[x ∈ R_m]

Where R_m = leaf regions, c_m = leaf predictions (mean of y in leaf)
```

### Random Forest Ensemble:
```
F(x) = (1/B) Σ_{b=1}^{B} f_b(x)

Where:
  B     = number of trees
  f_b   = b-th decision tree trained on bootstrap sample
  Each tree uses random subset of √d features at each split
```

### Bias-Variance Decomposition:
```
MSE = Bias² + Variance + Irreducible Noise

Bagging reduces: Variance (averaged over B trees)
Trade-off: Slight increase in bias vs single tree
Result: Lower overall MSE
```

---

## 🔑 Key Hyperparameters

| Parameter | Description | Typical Range |
|-----------|-------------|--------------|
| `n_estimators` | Number of trees | 100–500 |
| `max_depth` | Max tree depth (None=unlimited) | 5–30 or None |
| `min_samples_leaf` | Min samples per leaf | 1–20 |
| `max_features` | Features per split | 'sqrt', 'log2', 0.3–0.8 |
| `max_samples` | Bootstrap sample size | 0.6–1.0 |

---

## ✅ When to Use Random Forest

- Moderate to large datasets (> 500 observations)
- Non-linear patterns in the series
- When you want a **robust, low-tuning** baseline ML model
- Feature importance is needed
- When XGBoost overfits and RF provides better generalization

## ❌ When NOT to Use

- Very small datasets (< 200 obs) — bagging helps little
- When prediction intervals are needed (native OOB CI approximation is weak)
- Pure trend extrapolation — trees can't extrapolate beyond training range
- When interpretability of individual predictions matters (use linear models)

---

## 🌍 Real-World Use Cases

| Domain | Application |
|--------|-------------|
| Retail | Weekly sales with promotions and holidays |
| Energy | Short-term load forecasting |
| Healthcare | Patient readmission risk (temporal features) |
| Finance | Credit risk scoring with time-based features |

---

## ⚡ Complexity

| Operation | Time | Space |
|-----------|------|-------|
| Training (B trees) | O(B × n × d × log n) | O(B × n) |
| Prediction | O(B × depth) | O(B × depth) |
| OOB evaluation | O(n × d) | O(n) |

Embarrassingly parallelizable (set `n_jobs=-1`).

---

## 📊 Random Forest vs XGBoost (Time Series)

| Property | Random Forest | XGBoost |
|----------|--------------|---------|
| Training | Parallel | Sequential |
| Speed | Faster | Slower (but tuned models faster) |
| Accuracy | Good | Usually better |
| Hyperparameter sensitivity | Low | High |
| Overfitting risk | Lower | Higher (without tuning) |
| Default performance | Good | Needs tuning |
| Feature interactions | Implicit | Explicit + regularized |

---

## 🔄 Workflow

```
1. Engineer lag + rolling + calendar features
2. Time-ordered train/val/test split
3. Fit RandomForestRegressor (start with n_estimators=200)
4. Evaluate OOB score as quick CV proxy
5. TimeSeriesSplit cross-validation for formal evaluation
6. Tune max_depth, min_samples_leaf with CV
7. Inspect feature importances (mean decrease impurity or permutation)
8. Forecast and evaluate on test set
```

---

## ⚠️ Edge Cases

- **Extrapolation**: RF predictions are capped at the max training target — fails for upward trending series without log transform or trend feature
- **Imbalanced temporal distribution**: Recent data may be underrepresented in bootstrap samples — consider `max_samples` weighting
- **High-dimensional feature space**: With many lags, RF may ignore the most important features — use feature selection
