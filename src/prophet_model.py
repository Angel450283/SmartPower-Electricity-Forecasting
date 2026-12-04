import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==============================
# LOAD CLEANED DATA
# ==============================

df = pd.read_csv("outputs/AEP_cleaned_hourly.csv")

df["Datetime"] = pd.to_datetime(df["Datetime"])

df = df.sort_values("Datetime")

df = df.set_index("Datetime")

hourly_series = df["AEP_MW"]


# ==============================
# DAILY AGGREGATION
# ==============================

daily_series = hourly_series.resample("D").mean()

daily_series = daily_series.dropna()


# ==============================
# PREPARE PROPHET DATA
# ==============================

prophet_df = daily_series.reset_index()

prophet_df.columns = ["ds", "y"]


# ==============================
# TRAIN / TEST SPLIT
# ==============================

split_index = int(len(prophet_df) * 0.80)

train = prophet_df.iloc[:split_index].copy()

test = prophet_df.iloc[split_index:].copy()


print("===== PROPHET FORECASTING =====")

print("Total daily observations:", len(prophet_df))

print("Training observations:", len(train))

print("Testing observations:", len(test))

print(
    "Training period:",
    train["ds"].min(),
    "to",
    train["ds"].max()
)

print(
    "Testing period:",
    test["ds"].min(),
    "to",
    test["ds"].max()
)


# ==============================
# PROPHET MODEL
# ==============================

print("\nTraining Prophet model...")

model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
    seasonality_mode="additive"
)


# ==============================
# TRAIN MODEL
# ==============================

model.fit(train)


# ==============================
# CREATE FUTURE DATES
# ==============================

future = model.make_future_dataframe(
    periods=len(test),
    freq="D"
)


# ==============================
# FORECAST
# ==============================

forecast = model.predict(future)


# Get only test period forecasts
forecast_test = forecast[
    forecast["ds"].isin(test["ds"])
].copy()


# ==============================
# ALIGN VALUES
# ==============================

actual = test["y"].values

predicted = forecast_test["yhat"].values


# ==============================
# METRICS
# ==============================

mae = mean_absolute_error(
    actual,
    predicted
)

rmse = np.sqrt(
    mean_squared_error(
        actual,
        predicted
    )
)

mape = np.mean(
    np.abs(
        (actual - predicted) / actual
    )
) * 100


print("\n===== PROPHET RESULTS =====")

print("MAE:", round(mae, 2))

print("RMSE:", round(rmse, 2))

print("MAPE:", round(mape, 2), "%")


# ==============================
# SAVE FORECAST RESULTS
# ==============================

os.makedirs("outputs", exist_ok=True)

results = pd.DataFrame({
    "Datetime": test["ds"].values,
    "Actual": actual,
    "Prophet_Forecast": predicted
})

results.to_csv(
    "outputs/prophet_results.csv",
    index=False
)


# ==============================
# SAVE METRICS
# ==============================

metrics = pd.DataFrame({
    "Model": ["Prophet"],
    "MAE": [mae],
    "RMSE": [rmse],
    "MAPE": [mape]
})

metrics.to_csv(
    "outputs/prophet_metrics.csv",
    index=False
)


# ==============================
# FORECAST GRAPH
# ==============================

plt.figure(figsize=(15, 6))

plt.plot(
    test["ds"],
    actual,
    label="Actual"
)

plt.plot(
    test["ds"],
    predicted,
    label="Prophet"
)

plt.title(
    "Daily Electricity Consumption Forecast - Prophet"
)

plt.xlabel("Date")

plt.ylabel(
    "Average Electricity Consumption (MW)"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "outputs/prophet_forecast.png",
    dpi=300
)

plt.show()


# ==============================
# PROPHET COMPONENTS
# ==============================

fig = model.plot_components(forecast)

fig.set_size_inches(14, 10)

plt.tight_layout()

plt.savefig(
    "outputs/prophet_components.png",
    dpi=300
)

plt.show()


# ==============================
# FINAL OUTPUT
# ==============================

print("\n===== FILES SAVED =====")

print("outputs/prophet_results.csv")

print("outputs/prophet_metrics.csv")

print("outputs/prophet_forecast.png")

print("outputs/prophet_components.png")

print("\nProphet forecasting completed successfully.")