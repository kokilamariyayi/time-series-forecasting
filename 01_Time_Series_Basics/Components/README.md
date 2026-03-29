# 🔍 Time Series Components: Trend, Seasonality & Noise

## 📌 Concept Explanation

Every time series can be decomposed into three fundamental components:

| Component | Symbol | Description |
|-----------|--------|-------------|
| **Trend (T)** | T_t | Long-term direction of the series |
| **Seasonality (S)** | S_t | Periodic, calendar-driven pattern |
| **Noise / Residual (ε)** | ε_t | Random, unexplainable fluctuation |

---

## 📐 Mathematical Formulation

### Additive Model
```
Y(t) = T(t) + S(t) + ε(t)
```
Use when: seasonal variation is roughly **constant** across all levels.

### Multiplicative Model
```
Y(t) = T(t) × S(t) × ε(t)
```
Use when: seasonal variation **increases proportionally** with the trend level.

### Log-Additive (Multiplicative → Additive)
```
log(Y(t)) = log(T(t)) + log(S(t)) + log(ε(t))
```

---

## ✅ When to Use Decomposition

- Exploratory data analysis before model selection
- Identifying whether trend/seasonality exists
- Deseasonalizing data for forecasting
- Detecting structural breaks or anomalies

## ❌ When NOT to Use

- Very short series (< 2 full seasonal cycles)
- High-frequency data with complex, irregular patterns
- When components are heavily entangled (use STL instead)

---

## 🌍 Real-World Use Cases

| Use Case | Dominant Component |
|----------|--------------------|
| Retail sales | Strong seasonality (holiday peaks) |
| Population growth | Strong trend |
| Stock market | Mostly noise with weak trend |
| Electricity demand | Trend + daily/weekly seasonality |

---

## ⚡ Advantages & Disadvantages

| Advantages | Disadvantages |
|-----------|--------------|
| Interpretable output | Classical decomposition assumes fixed seasonality |
| Easy visualization | Sensitive to outliers |
| Foundation for many models | End-points have no decomposition (edge artifacts) |
| Model-free approach | Additive/multiplicative choice may be wrong |

---

## 🔄 Step-by-Step Workflow

```
1. Load and plot the raw time series
2. Visually inspect for trend and seasonality
3. Choose decomposition type (additive vs multiplicative)
4. Apply decomposition (classical or STL)
5. Plot each component separately
6. Analyze residuals for randomness (should be white noise)
7. Use components to inform model selection
```

---

## 💻 Implementation
