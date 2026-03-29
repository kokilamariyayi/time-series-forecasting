# 📚 01 — Time Series Basics

> Before building models, you must understand the raw material: what makes a time series tick.

---

## 📂 Topics in This Section

| Folder | What You'll Learn |
|--------|------------------|
| `Components/` | Decomposing series into Trend, Seasonality, and Noise |
| `Stationarity/` | What stationarity is, why it matters, and how to test for it |
| `Autocorrelation/` | ACF and PACF — understanding temporal dependencies |

---

## 🧩 What is a Time Series?

A time series is any dataset where values are collected at **regular time intervals**:

```
t:  Jan  Feb  Mar  Apr  May  Jun ...
y:  100  120  115  130  145  140 ...
```

The key property: **time ordering matters**. Shuffling destroys information.

---

## 🔬 The Three Pillars

### 1. Trend
The overall direction of the series. May be linear or non-linear.

### 2. Seasonality
Regular, calendar-driven patterns (weekly, monthly, yearly cycles).

### 3. Noise (Residuals / Irregular)
Random fluctuations that cannot be explained by trend or seasonality.

---

## 📐 Additive vs Multiplicative Decomposition

| Type | Formula | Use When |
|------|---------|----------|
| **Additive** | `y = Trend + Season + Noise` | Seasonal amplitude is constant |
| **Multiplicative** | `y = Trend × Season × Noise` | Seasonal amplitude grows with level |

---

## 🧪 Stationarity — The Foundation of Classical Models

A series is **stationary** if its statistical properties (mean, variance, autocovariance) do not change over time.

Most classical models (ARIMA, ARMA) require stationary data.

**Tests:**
- **ADF Test** (Augmented Dickey-Fuller): H₀ = unit root (non-stationary)
- **KPSS Test**: H₀ = stationary

---

## 📉 Autocorrelation

- **ACF** (AutoCorrelation Function): Correlation of series with itself at lag k
- **PACF** (Partial ACF): Correlation at lag k, controlling for shorter lags

Used to identify AR and MA orders in ARIMA modeling.

---

## 🔗 Next Steps

After mastering basics → move to **02_Data_Preprocessing** to handle real messy data.
