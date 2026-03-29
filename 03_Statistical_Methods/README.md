# 📉 03 — Statistical Methods

> Smooth, extrapolate, and forecast with classical statistical techniques — no ARIMA required.

---

## 📂 Methods in This Section

| Method | Description | Best For |
|--------|-------------|---------|
| `Moving_Average/` | Simple, weighted, cumulative moving averages | Trend smoothing, noise reduction |
| `Exponential_Smoothing/` | SES and Double Exponential Smoothing | Level + trend, short forecasts |
| `Holt_Winters/` | Triple Exponential Smoothing | Level + trend + seasonality |

---

## 🔑 Conceptual Overview

These methods differ from ARIMA in that they are **algorithm-based** rather than model-based — they do not assume any specific data-generating process and do not produce p-values or hypothesis tests.

| Property | Statistical Methods | ARIMA |
|----------|--------------------|----- |
| Interpretability | High | Moderate |
| Assumptions | Few | Many |
| Confidence intervals | Approximate | Proper statistical |
| Handles seasonality | Holt-Winters | SARIMA |
| Parameter estimation | Direct | MLE |
| Requires stationarity | No | Yes |

---

## 🔗 Progression

```
Simple Moving Average
    → Exponential Smoothing (adds adaptive weighting)
        → Double Exponential Smoothing (adds trend)
            → Holt-Winters (adds seasonality)
                → ETS model (formal statistical framework)
```
