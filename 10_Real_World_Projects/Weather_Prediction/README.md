# 🌤️ Project: Weather Temperature Forecasting

## Goal
Forecast daily temperature using both univariate and multivariate approaches.

## Models
- **SARIMAX**: temperature with humidity + pressure as exogenous variables
- **Multivariate LSTM**: all 4 climate features as inputs

## Key Concept
Multivariate models use additional correlated time series (humidity, pressure, wind)
to improve target (temperature) forecasts.

## Files
- `weather_forecasting.py` — Full pipeline with synthetic climate data
