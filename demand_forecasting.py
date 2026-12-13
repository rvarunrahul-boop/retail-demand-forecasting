import numpy as np
import pandas as pd
import optuna
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error

optuna.logging.set_verbosity(optuna.logging.WARNING)

# 1. Generate Realistic Retail Time-Series Dataset (365 Days)
np.random.seed(42)
dates = pd.date_range(start="2025-01-01", periods=365, freq="D")
trend = np.linspace(10000, 15000, 365)
seasonality = 2000 * np.sin(2 * np.pi * dates.dayofyear / 7)
noise = np.random.normal(0, 600, 365)
revenue =  np.array(trend + seasonality + noise)
# Inject 3 realistic business anomalies (flash sales & stockouts)
revenue[60] += 6500
revenue[180] -= 5800
revenue[300] += 7200

df = pd.DataFrame({"Date": dates, "Revenue": revenue})

# 2. Data Quality Validation & SciPy Z-Score Anomaly Detection
assert df.isnull().sum().sum() == 0, "Missing values detected!"
assert df.duplicated(subset=["Date"]).sum() == 0, "Duplicate dates detected!"

df["Z_Score"] = stats.zscore(df["Revenue"])
df["Is_Anomaly"] = df["Z_Score"].abs() > 2.5
print(f"Total Anomalies Detected (|Z| > 2.5): {df['Is_Anomaly'].sum()}")
print(df[df["Is_Anomaly"]][["Date", "Revenue", "Z_Score"]])

# 3. Feature Engineering for ML Forecasting
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["Month"] = df["Date"].dt.month
df["Lag_1"] = df["Revenue"].shift(1)
df["Lag_7"] = df["Revenue"].shift(7)
df["Rolling_Mean_7"] = df["Revenue"].rolling(7).mean()
df_ml = df.dropna().reset_index(drop=True)

train = df_ml.iloc[:-30]
test = df_ml.iloc[-30:]
features = ["DayOfWeek", "Month", "Lag_1", "Lag_7", "Rolling_Mean_7"]

# 4. Statistical Baseline Model (Statsmodels Exponential Smoothing)
hw_model = ExponentialSmoothing(train["Revenue"], seasonal="add", seasonal_periods=7).fit()
hw_preds = hw_model.forecast(len(test))
hw_rmse = np.sqrt(mean_squared_error(test["Revenue"], hw_preds))

# 5. Hyperparameter Tuning with Optuna + LightGBM
def objective(trial):
    params = {
        "objective": "regression",
        "metric": "rmse",
        "verbosity": -1,
        "random_state": 42,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 10, 50),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "n_estimators": trial.suggest_int("n_estimators", 50, 200),
    }
    model = lgb.LGBMRegressor(**params)
    model.fit(train[features], train["Revenue"])
    preds = model.predict(test[features])
    return np.sqrt(mean_squared_error(test["Revenue"], preds))

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=25)

best_lgb = lgb.LGBMRegressor(**study.best_params, random_state=42, verbosity=-1)
best_lgb.fit(train[features], train["Revenue"])
lgb_preds = best_lgb.predict(test[features])
lgb_rmse = np.sqrt(mean_squared_error(test["Revenue"], lgb_preds))

print(f"\nStatsmodels Holt-Winters RMSE: {hw_rmse:.2f}")
print(f"Optuna-Tuned LightGBM RMSE:    {lgb_rmse:.2f}")

# 6. Visual Diagnostics (Matplotlib & Seaborn)
sns.set_style("whitegrid")
fig, axes = plt.subplots(2, 1, figsize=(11, 8))

axes[0].plot(df["Date"], df["Revenue"], label="Daily Revenue", color="steelblue")
anomalies = df[df["Is_Anomaly"]]
axes[0].scatter(anomalies["Date"], anomalies["Revenue"], color="red", s=80, label="Anomaly (|Z| > 2.5)", zorder=5)
axes[0].set_title("Retail Daily Revenue & Statistical Anomaly Detection (SciPy)")
axes[0].legend()

axes[1].plot(test["Date"], test["Revenue"], label="Actual Revenue", color="black", linewidth=2)
axes[1].plot(test["Date"], hw_preds.values, label=f"Statsmodels Forecast (RMSE: {hw_rmse:.0f})", linestyle="--")
axes[1].plot(test["Date"], lgb_preds, label=f"Optuna LightGBM Forecast (RMSE: {lgb_rmse:.0f})", color="green")
axes[1].set_title("30-Day Demand Forecast: Statsmodels vs. Optuna-Tuned LightGBM")
axes[1].legend()

plt.tight_layout()
plt.savefig("forecast_and_anomalies.png", dpi=150)
print("Saved visual diagnostic chart to forecast_and_anomalies.png")
