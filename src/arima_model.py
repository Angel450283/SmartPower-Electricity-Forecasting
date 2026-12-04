
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==============================
# CREATE OUTPUT FOLDER
# ==============================

os.makedirs("outputs", exist_ok=True)


# ==============================
# LOAD CLEANED HOURLY DATA
# ==============================

df = pd.read_csv("outputs/AEP_cleaned_hourly.csv")

df["Datetime"] = pd.to_datetime(df["Datetime"])

df = df.sort_values("Datetime")

df = df.set_index("Datetime")

series = df["AEP_MW"]


# ==============================
# TRAIN-TEST SPLIT
# ==============================

split_index = int(len(series) * 0.8)

train = series.iloc[:split_index]

test = series.iloc[split_index:]

print("===== ARIMA FORECASTING =====")

print("Total observations:", len(series))
print("Training observations:", len(train))
print("Testing observations:", len(test))

print("Train period:", train.index.min(), "to", train.index.max())
print("Test period:", test.index.min(), "to", test.index.max())


# ==============================
# ADF STATIONARITY TEST
# ==============================

print("\n===== ADF TEST: ORIGINAL TRAINING DATA =====")

adf_result = adfuller(train.dropna())

print("ADF Statistic:", adf_result[0])
print("p-value:", adf_result[1])

if adf_result[1] <= 0.05:
    print("Series is stationary")
else:
    print("Series is non-stationary")


# ==============================
# DIFFERENCING FOR ACF AND PACF
# ==============================

# First-order differencing (d=1)
differenced_train = train.diff().dropna()

print("\n===== ADF TEST: AFTER DIFFERENCING =====")

adf_diff_result = adfuller(differenced_train.dropna())

print("ADF Statistic:", adf_diff_result[0])
print("p-value:", adf_diff_result[1])

if adf_diff_result[1] <= 0.05:
    print("Differenced series is stationary")
else:
    print("Differenced series is non-stationary")


# ==============================
# ACF AND PACF ANALYSIS
# ==============================

print("\nGenerating ACF and PACF plots...")

plt.figure(figsize=(12, 5))
plot_acf(differenced_train, lags=40)
plt.title("ARIMA - ACF Plot")
plt.tight_layout()
plt.savefig("outputs/arima_acf.png", dpi=300)
plt.show()

plt.figure(figsize=(12, 5))
plot_pacf(differenced_train, lags=40, method="ywm")
plt.title("ARIMA - PACF Plot")
plt.tight_layout()
plt.savefig("outputs/arima_pacf.png", dpi=300)
plt.show()


# ==============================
# ARIMA MODEL
# ==============================

print("\nTraining ARIMA model...")

model = ARIMA(train, order=(1, 1, 1))

model_fit = model.fit()

forecast = model_fit.forecast(steps=len(test))


# ==============================
# EVALUATION
# ==============================

mae = mean_absolute_error(test, forecast)

rmse = np.sqrt(mean_squared_error(test, forecast))

mape = np.mean(
    np.abs((test.values - forecast.values) / test.values)
) * 100


print("\n===== ARIMA RESULTS =====")

print("MAE :", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("MAPE:", round(mape, 2), "%")


# ==============================
# SAVE RESULTS
# ==============================

results = pd.DataFrame({
    "Datetime": test.index,
    "Actual": test.values,
    "ARIMA_Forecast": forecast.values
})

results.to_csv("outputs/arima_results.csv", index=False)


print("\n===== FILES SAVED =====")

print("outputs/arima_acf.png")
print("outputs/arima_pacf.png")
print("outputs/arima_results.csv")

print("\nARIMA forecasting completed successfully.")
