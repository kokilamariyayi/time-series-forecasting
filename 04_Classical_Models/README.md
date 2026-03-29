# 📐 04 — Classical Forecasting Models

Statistical models grounded in theory. Require stationarity, provide interpretable coefficients and confidence intervals.

## 📂 Models

| Model | Full Name | Parameters | Complexity |
|-------|-----------|------------|-----------|
| `AR/` | AutoRegressive | p | ★☆☆☆ |
| `MA/` | Moving Average | q | ★☆☆☆ |
| `ARMA/` | AR + MA | p, q | ★★☆☆ |
| `ARIMA/` | ARIMA | p, d, q | ★★☆☆ |
| `SARIMA/` | Seasonal ARIMA | p,d,q × P,D,Q,m | ★★★☆ |
| `SARIMAX/` | SARIMA + Exogenous | + X | ★★★★ |

## 🔑 Choosing Between Models

```
Non-stationary? → ARIMA (add d > 0)
Has seasonality? → SARIMA (add seasonal terms)
Has external predictors? → SARIMAX
Simple, stationary? → AR or MA
```

## 📖 Learning Order
AR → MA → ARMA → ARIMA → SARIMA → SARIMAX
