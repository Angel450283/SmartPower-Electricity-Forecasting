import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose


# ==============================
# LOAD CLEANED DATA
# ==============================

df = pd.read_csv("outputs/AEP_cleaned_hourly.csv")

df["Datetime"] = pd.to_datetime(df["Datetime"])

df = df.sort_values("Datetime")

df = df.set_index("Datetime")

series = df["AEP_MW"]


# ==============================
# STATIONARITY CHECK
# ==============================

print("===== STATIONARITY CHECK =====")

adf_result = adfuller(series)

adf_statistic = adf_result[0]
p_value = adf_result[1]

print("ADF Statistic:", round(adf_statistic, 4))
print("p-value:", round(p_value, 6))

if p_value < 0.05:
    print("Result: The series is stationary.")
else:
    print("Result: The series is non-stationary.")


# ==============================
# DAILY AGGREGATION
# ==============================

daily_series = series.resample("D").mean()

print("\n===== DAILY SERIES =====")
print("Daily observations:", len(daily_series))
print("Start:", daily_series.index.min())
print("End:", daily_series.index.max())


# ==============================
# SEASONAL DECOMPOSITION
# ==============================

print("\nPerforming seasonal decomposition...")

# Weekly seasonality for daily electricity consumption
decomposition = seasonal_decompose(
    daily_series,
    model="additive",
    period=7
)


# ==============================
# SAVE DECOMPOSITION PLOT
# ==============================

os.makedirs("outputs", exist_ok=True)

fig = decomposition.plot()

fig.set_size_inches(14, 10)

plt.tight_layout()

plt.savefig(
    "outputs/seasonal_decomposition.png",
    dpi=300
)

plt.show()


# ==============================
# SAVE COMPONENTS
# ==============================

decomposition_data = pd.DataFrame({
    "Observed": decomposition.observed,
    "Trend": decomposition.trend,
    "Seasonal": decomposition.seasonal,
    "Residual": decomposition.resid
})

decomposition_data.to_csv(
    "outputs/decomposition_components.csv"
)


print("\n===== FILES SAVED =====")
print("outputs/seasonal_decomposition.png")
print("outputs/decomposition_components.csv")