import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


# ==============================
# LOAD CLEANED DATA
# ==============================

df = pd.read_csv("outputs/AEP_cleaned_hourly.csv")

df["Datetime"] = pd.to_datetime(df["Datetime"])

df = df.sort_values("Datetime")

df = df.set_index("Datetime")

hourly_series = df["AEP_MW"]

# Convert hourly consumption to daily average
daily_series = hourly_series.resample("D").mean()

daily_series = daily_series.dropna()


# ==============================
# TRAIN / TEST SPLIT
# ==============================

split_index = int(len(daily_series) * 0.80)

train = daily_series.iloc[:split_index]

test = daily_series.iloc[split_index:]

print("===== DAILY CLASSICAL FORECASTING =====")

print("Total daily observations:", len(daily_series))

print("Training observations:", len(train))

print("Testing observations:", len(test))

print("Training period:", train.index.min(), "to", train.index.max())

print("Testing period:", test.index.min(), "to", test.index.max())


# ==============================
# SARIMA MODEL
# ==============================

print("\n===== SARIMA =====")

print("Training SARIMA model...")

sarima_model = SARIMAX(
    train,
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 7),
    enforce_stationarity=False,
    enforce_invertibility=False
)

sarima_fit = sarima_model.fit(
    disp=False
)

sarima_forecast = sarima_fit.forecast(
    steps=len(test)
)

sarima_forecast.index = test.index


# ==============================
# SARIMA METRICS
# ==============================

sarima_mae = mean_absolute_error(
    test,
    sarima_forecast
)

sarima_rmse = np.sqrt(
    mean_squared_error(
        test,
        sarima_forecast
    )
)

sarima_mape = np.mean(
    np.abs(
        (test - sarima_forecast) / test
    )
) * 100


print("SARIMA MAE:", round(sarima_mae, 2))

print("SARIMA RMSE:", round(sarima_rmse, 2))

print("SARIMA MAPE:", round(sarima_mape, 2), "%")


# ==============================
# HOLT-WINTERS MODEL
# ==============================

print("\n===== HOLT-WINTERS =====")

print("Training Holt-Winters model...")

holt_model = ExponentialSmoothing(
    train,
    trend="add",
    seasonal="add",
    seasonal_periods=7,
    initialization_method="estimated"
)

holt_fit = holt_model.fit(
    optimized=True
)

holt_forecast = holt_fit.forecast(
    steps=len(test)
)

holt_forecast.index = test.index


# ==============================
# HOLT-WINTERS METRICS
# ==============================

holt_mae = mean_absolute_error(
    test,
    holt_forecast
)

holt_rmse = np.sqrt(
    mean_squared_error(
        test,
        holt_forecast
    )
)

holt_mape = np.mean(
    np.abs(
        (test - holt_forecast) / test
    )
) * 100


print("Holt-Winters MAE:", round(holt_mae, 2))

print("Holt-Winters RMSE:", round(holt_rmse, 2))

print("Holt-Winters MAPE:", round(holt_mape, 2), "%")


# ==============================
# SAVE FORECAST RESULTS
# ==============================

os.makedirs("outputs", exist_ok=True)

results = pd.DataFrame({
    "Datetime": test.index,
    "Actual": test.values,
    "SARIMA_Forecast": sarima_forecast.values,
    "Holt_Winters_Forecast": holt_forecast.values
})

results.to_csv(
    "outputs/classical_model_results.csv",
    index=False
)


# ==============================
# SAVE MODEL METRICS
# ==============================

metrics = pd.DataFrame({
    "Model": [
        "SARIMA",
        "Holt-Winters"
    ],
    "MAE": [
        sarima_mae,
        holt_mae
    ],
    "RMSE": [
        sarima_rmse,
        holt_rmse
    ],
    "MAPE": [
        sarima_mape,
        holt_mape
    ]
})

metrics.to_csv(
    "outputs/classical_model_metrics.csv",
    index=False
)


# ==============================
# FORECAST VISUALIZATION
# ==============================

plt.figure(figsize=(15, 6))

plt.plot(
    test.index,
    test.values,
    label="Actual"
)

plt.plot(
    test.index,
    sarima_forecast.values,
    label="SARIMA"
)

plt.plot(
    test.index,
    holt_forecast.values,
    label="Holt-Winters"
)

plt.title("Daily Electricity Consumption Forecast")

plt.xlabel("Date")

plt.ylabel("Average Electricity Consumption (MW)")

plt.legend()

plt.tight_layout()

plt.savefig(
    "outputs/classical_forecast_comparison.png",
    dpi=300
)

plt.show()


# ==============================
# FINAL OUTPUT
# ==============================

print("\n===== FILES SAVED =====")

print("outputs/classical_model_results.csv")

print("outputs/classical_model_metrics.csv")

print("outputs/classical_forecast_comparison.png")

print("\nClassical forecasting completed successfully.")