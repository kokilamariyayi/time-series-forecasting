# 📈 Project: Stock Price Forecasting

## Goal
Predict next-day log returns of AAPL stock using ARIMA and XGBoost with technical indicators.

## Key Insight
Stock prices are near-random. Directional Accuracy (DA) > 55% is practically meaningful.

## Models
- **ARIMA(1,0,1)** on log returns (already stationary)
- **XGBoost** with RSI, MACD, Bollinger Bands, SMA ratios, volume indicators

## Evaluation
- MAE, RMSE for magnitude
- **Directional Accuracy** (%) for trading signal quality

## Files
- `stock_forecasting.py` — Complete pipeline with fallback to simulated data
