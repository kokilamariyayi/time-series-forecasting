# 🌍 10 — Real-World Projects

Apply everything learned to real datasets and business problems.

## 📂 Projects

| Project | Models Used | Key Concepts |
|---------|------------|-------------|
| `Stock_Forecasting/` | ARIMA, XGBoost + technical indicators | Log returns, directional accuracy |
| `Weather_Prediction/` | SARIMAX, Multivariate LSTM | Exogenous features, multivariate DL |
| `Sales_Forecasting/` | SARIMA, XGBoost, Naive | Multi-product, seasonality, promotions |

## 🔑 Lessons from Real-World Forecasting

1. **Always establish a naive baseline first** — if your model can't beat "same period last year," rethink.
2. **Domain knowledge matters** — knowing Black Friday exists is worth 10 extra lag features.
3. **Data quality > model sophistication** — garbage in, garbage out.
4. **Forecast uncertainty** — a point forecast without a confidence interval is misleading.
5. **Monitor in production** — forecasts degrade over time; retrain regularly.
