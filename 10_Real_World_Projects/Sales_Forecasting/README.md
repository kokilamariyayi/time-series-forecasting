# 🛒 Project: Retail Sales Forecasting

## Goal
Forecast weekly sales for 3 product categories using multiple models.

## Models
- **Seasonal Naive** (baseline)
- **SARIMA(1,1,1)(1,1,1)[52]** per product
- **XGBoost** with lag, rolling, and calendar features

## Key Concepts
- Holiday effect engineering (Black Friday, Christmas)
- Promotion flag as exogenous feature
- Multi-product forecasting

## Files
- `sales_forecasting.py` — Full multi-product pipeline
