# Retail Demand Forecasting & Statistical Anomaly Detection Pipeline

An end-to-end time-series analytics pipeline that validates retail revenue data quality, flags statistical outliers using SciPy Z-scores, benchmarks Statsmodels Holt-Winters against Optuna-tuned LightGBM forecasting models, and generates visual diagnostics.

## Tech Stack
- **Data & Statistics:** Python, Pandas, NumPy, SciPy
- **Forecasting & Tuning:** Statsmodels (Holt-Winters), LightGBM, Optuna, Scikit-learn
- **Visualization:** Matplotlib, Seaborn

## Key Results
- **Anomaly Detection:** Flagged extreme revenue drops (`Z = -3.22`) and spikes (`Z = +3.79`) at `|Z| > 2.5`.
- **Model Benchmarking:** Statsmodels Holt-Winters (`RMSE: 509.00`) outperformed Optuna-tuned LightGBM (`RMSE: 659.97`) on seasonal demand patterns.

![Forecast and Anomalies](forecast_and_anomalies.png)
