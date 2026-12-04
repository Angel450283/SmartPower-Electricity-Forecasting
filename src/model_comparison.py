import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error
# ==============================
# LOAD MODEL RESULTS
# ==============================
arima = pd.read_csv("outputs/arima_results.csv")
xgb = pd.read_csv("outputs/xgboost_results.csv")
lstm = pd.read_csv("outputs/lstm_results.csv")
# Convert datetime
arima["Datetime"] = pd.to_datetime(arima["Datetime"])
xgb["Datetime"] = pd.to_datetime(xgb["Datetime"])
lstm["Datetime"] = pd.to_datetime(lstm["Datetime"])
# ==============================
# MERGE RESULTS
# ==============================
results = arima.merge(
    xgb[["Datetime", "XGBoost_Forecast"]],
    on="Datetime",
    how="inner"
)
results = results.merge(
    lstm[["Datetime", "LSTM_Forecast"]],
    on="Datetime",
    how="inner"
)
# Keep only rows where all models have results
results = results.dropna()
print("===== COMMON TEST PERIOD =====")
print("Observations:", len(results))
print("Start:", results["Datetime"].min())
print("End:", results["Datetime"].max())
# ==============================
# CALCULATE COMMON METRICS
# ==============================
actual = results["Actual"]
arima_forecast = results["ARIMA_Forecast"]
xgb_forecast = results["XGBoost_Forecast"]
lstm_forecast = results["LSTM_Forecast"]
def calculate_metrics(actual, forecast):
    mae = mean_absolute_error(actual, forecast)
    rmse = np.sqrt(
        mean_squared_error(actual, forecast)
    )
    mape = np.mean(
        np.abs((actual - forecast) / actual)
    ) * 100
    return mae, rmse, mape
arima_mae, arima_rmse, arima_mape = calculate_metrics(
    actual, arima_forecast
)
xgb_mae, xgb_rmse, xgb_mape = calculate_metrics(
    actual, xgb_forecast
)
lstm_mae, lstm_rmse, lstm_mape = calculate_metrics(
    actual, lstm_forecast
)
# ==============================
# MODEL COMPARISON TABLE
# ==============================
comparison = pd.DataFrame({
    "Model": [
        "ARIMA",
        "XGBoost",
        "LSTM"
    ],

    "MAE": [
        arima_mae,
        xgb_mae,
        lstm_mae
    ],

    "RMSE": [
        arima_rmse,
        xgb_rmse,
        lstm_rmse
    ],

    "MAPE (%)": [
        arima_mape,
        xgb_mape,
        lstm_mape
    ]
})
comparison["MAE"] = comparison["MAE"].round(2)
comparison["RMSE"] = comparison["RMSE"].round(2)
comparison["MAPE (%)"] = comparison["MAPE (%)"].round(2)
print("\n===== MODEL COMPARISON =====")
print(comparison.to_string(index=False))
# ==============================
# SAVE COMPARISON TABLE
# ==============================
os.makedirs("outputs", exist_ok=True)
comparison.to_csv(
    "outputs/model_comparison.csv",
    index=False
)
# ==============================
# FORECAST VISUALIZATION
# ==============================
# Show the last 7 days of the common test period
plot_data = results.tail(24 * 7)
plt.figure(figsize=(15, 7))
plt.plot(
    plot_data["Datetime"],
    plot_data["Actual"],
    label="Actual"
)
plt.plot(
    plot_data["Datetime"],
    plot_data["ARIMA_Forecast"],
    label="ARIMA"
)
plt.plot(
    plot_data["Datetime"],
    plot_data["XGBoost_Forecast"],
    label="XGBoost"
)
plt.plot(
    plot_data["Datetime"],
    plot_data["LSTM_Forecast"],
    label="LSTM"
)
plt.title("Electricity Consumption Forecast Comparison")
plt.xlabel("Datetime")
plt.ylabel("Electricity Consumption (MW)")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(
    "outputs/model_forecast_comparison.png",
    dpi=300
)
plt.show()
print("\n===== FILES SAVED =====")
print("outputs/model_comparison.csv")
print("outputs/model_forecast_comparison.png")