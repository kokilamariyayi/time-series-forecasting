# 📊 07 — Evaluation Metrics for Time Series Forecasting

## 📌 Why Proper Evaluation Matters

Choosing the wrong metric leads to wrong conclusions. A model with low RMSE may still be worse than a naive forecast. Understanding each metric's assumptions and failure modes is crucial.

---

## 📐 Metric Reference Table

| Metric | Formula | Unit | Best Value | Sensitive to Outliers | Zero-Safe |
|--------|---------|------|-----------|----------------------|-----------|
| **MAE** | mean(\|y - ŷ\|) | Original | 0 | No | Yes |
| **MSE** | mean((y - ŷ)²) | Original² | 0 | Very | Yes |
| **RMSE** | √MSE | Original | 0 | Yes | Yes |
| **MAPE** | mean(\|y - ŷ\| / \|y\|) × 100 | % | 0% | No | ❌ No |
| **SMAPE** | mean(2\|y - ŷ\|/(|y|+|ŷ|)) × 100 | % | 0% | No | Partial |
| **MASE** | MAE / MAE_naive | Unitless | <1 | No | Yes |
| **R²** | 1 - SS_res/SS_tot | Unitless | 1.0 | Yes | Yes |
| **Theil's U** | RMSE_model / RMSE_naive | Unitless | <1 | Yes | Yes |

---

## 🔑 Which Metric to Use When?

| Situation | Recommended Metric |
|-----------|-------------------|
| Comparing across different series (different scales) | MASE or SMAPE |
| Series with zero values | MAE, RMSE, MASE |
| Penalize large errors more | RMSE |
| Interpretable % error | MAPE (if no zeros) |
| Business reporting | MAPE or SMAPE |
| Comparing to naive benchmark | MASE, Theil's U |
| ML model training loss | MSE or MAE |

---

## ⚠️ Common Pitfalls

1. **MAPE with near-zero actuals**: Blows up to infinity. Use SMAPE or MASE instead.
2. **RMSE vs MAE**: If outliers are artifacts, use MAE. If outliers are real, RMSE is appropriate.
3. **R² in time series**: Can be inflated by the trend. Use cautiously.
4. **Evaluating on normalized data**: Always inverse-transform before computing metrics.
5. **In-sample vs out-of-sample**: Always evaluate on held-out test data.

---

## 📁 Files

| File | Description |
|------|-------------|
| `metrics.py` | All metric implementations + comparison tools |
| `README.md` | This file |
