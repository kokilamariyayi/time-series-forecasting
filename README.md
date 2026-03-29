# 📈 Time Series Analysis & Forecasting — Complete Repository

> A portfolio-level, production-grade resource for mastering Time Series from fundamentals to state-of-the-art deep learning models.

---

## 🗂️ Repository Structure

```
time-series-repo/
├── 01_Time_Series_Basics/
│   ├── Components/              # Trend, Seasonality, Noise
│   ├── Stationarity/            # ADF, KPSS tests
│   └── Autocorrelation/         # ACF, PACF plots
├── 02_Data_Preprocessing/
│   ├── Missing_Values/          # Imputation strategies
│   ├── Scaling_Normalization/   # MinMax, StandardScaler
│   ├── Decomposition/           # STL, classical decomposition
│   └── Resampling/              # Upsampling, downsampling
├── 03_Statistical_Methods/
│   ├── Moving_Average/          # SMA, WMA, CMA
│   ├── Exponential_Smoothing/   # SES, DES
│   └── Holt_Winters/            # Additive & Multiplicative
├── 04_Classical_Models/
│   ├── AR/                      # AutoRegressive
│   ├── MA/                      # Moving Average model
│   ├── ARMA/
│   ├── ARIMA/
│   ├── SARIMA/
│   └── SARIMAX/
├── 05_Machine_Learning/
│   ├── Linear_Regression/       # Time-based features
│   ├── Random_Forest/
│   └── XGBoost/
├── 06_Deep_Learning/
│   ├── RNN/
│   ├── LSTM/
│   └── GRU/
├── 07_Evaluation_Metrics/       # MAE, RMSE, MAPE, SMAPE
├── 08_Feature_Engineering/      # Lag features, rolling stats
├── 09_Model_Comparison/         # Head-to-head benchmarks
└── 10_Real_World_Projects/
    ├── Stock_Forecasting/
    ├── Weather_Prediction/
    └── Sales_Forecasting/
```

---

## 🧭 Learning Roadmap

```
BEGINNER
  │
  ├── 01 → Understand what a time series is (components, stationarity, ACF/PACF)
  ├── 02 → Learn how to clean and preprocess time series data
  ├── 03 → Apply statistical smoothing methods
  │
INTERMEDIATE
  │
  ├── 04 → Master classical models (AR → MA → ARMA → ARIMA → SARIMA → SARIMAX)
  ├── 07 → Learn how to evaluate model performance rigorously
  ├── 08 → Build powerful time-based features
  │
ADVANCED
  │
  ├── 05 → Apply ML models (Random Forest, XGBoost) to time series
  ├── 06 → Build deep learning models (RNN, LSTM, GRU)
  └── 09 → Compare models; choose the right one for the right problem
```

---

## 📌 What is a Time Series?

A **time series** is a sequence of observations indexed in time order. Examples:
- Daily stock closing prices
- Hourly temperature readings
- Monthly sales revenue
- Weekly website traffic

Time series analysis differs from traditional ML because **observations are not independent** — the order and temporal structure carry information.

---

## 🔑 Key Concepts at a Glance

| Concept | Description |
|--------|-------------|
| **Trend** | Long-term direction (up/down/flat) |
| **Seasonality** | Regular, periodic fluctuations |
| **Noise** | Random, unexplainable variation |
| **Stationarity** | Statistical properties constant over time |
| **Autocorrelation** | Correlation of a series with its own past values |
| **Lag** | Past time step used as a predictor |

---

## 🛠️ Tech Stack

| Library | Purpose |
|---------|---------|
| `numpy`, `pandas` | Data manipulation |
| `matplotlib`, `seaborn`, `plotly` | Visualization |
| `statsmodels` | Classical & statistical models |
| `scikit-learn` | ML models and preprocessing |
| `xgboost` | Gradient boosting |
| `tensorflow` / `torch` | Deep learning models |

Install all dependencies:

```bash
pip install numpy pandas matplotlib seaborn plotly statsmodels scikit-learn xgboost tensorflow torch
```

---

## 📊 Datasets Used

| Dataset | Source | Used In |
|---------|--------|---------|
| AirPassengers | Built-in / statsmodels | Basics, SARIMA |
| Yahoo Finance (AAPL) | `yfinance` | Stock Forecasting |
| Jena Climate | Kaggle | Weather Prediction |
| Retail Sales | US Census Bureau | Sales Forecasting |

---

## 🏆 Model Selection Guide

```
Is your data stationary?
  └── No → Difference it or use ARIMA/SARIMA
  └── Yes → Use AR, MA, ARMA

Is there strong seasonality?
  └── Yes → SARIMA, Holt-Winters, SARIMAX
  └── No → ARIMA, Exponential Smoothing

Large dataset with many features?
  └── Yes → XGBoost, Random Forest, LSTM
  └── No → ARIMA, Holt-Winters

Long-range dependencies?
  └── Yes → LSTM, GRU
  └── No → ARIMA, Random Forest
```

---

## 📁 Each Folder Contains

- `README.md` — Concept explanation, math, use cases
- `notebook.ipynb` — Step-by-step Jupyter notebook
- `implementation.py` — Clean, modular Python implementation
- `utils.py` — Reusable helper functions (where applicable)

---

## 🤝 Contributing

Pull requests are welcome. For major changes, open an issue first.

---

*Built for learning, portfolio demonstration, and real-world application.*
