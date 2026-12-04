import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt


# ==============================
# LOAD CLEANED DATA
# ==============================

df = pd.read_csv("outputs/AEP_cleaned_hourly.csv")

df["Datetime"] = pd.to_datetime(df["Datetime"])

df = df.sort_values("Datetime")

df = df.set_index("Datetime")

series = df["AEP_MW"]


# ==============================
# WEEKLY ROLLING BASELINE
# ==============================

window = 168

rolling_median = series.rolling(
    window=window,
    center=True
).median()


# ==============================
# ROBUST DEVIATION
# ==============================

deviation = np.abs(
    series - rolling_median
)

rolling_mad = deviation.rolling(
    window=window,
    center=True
).median()


# ==============================
# ROBUST ANOMALY SCORE
# ==============================

robust_score = (
    deviation /
    (rolling_mad + 1)
)


# ==============================
# DETECT ANOMALIES
# ==============================

threshold = 8

df["Rolling_Median"] = rolling_median

df["Anomaly_Score"] = robust_score

df["Anomaly"] = (
    df["Anomaly_Score"] > threshold
)


# Remove unavailable rolling values

analysis_df = df.dropna(
    subset=[
        "Rolling_Median",
        "Anomaly_Score"
    ]
)


anomalies = analysis_df[
    analysis_df["Anomaly"]
]


# ==============================
# SUMMARY
# ==============================

print("===== ANOMALY DETECTION =====")

print(
    "Total observations:",
    len(analysis_df)
)

print(
    "Detected anomalies:",
    len(anomalies)
)

print(
    "Anomaly percentage:",
    round(
        len(anomalies) /
        len(analysis_df) * 100,
        2
    ),
    "%"
)


# ==============================
# SAVE ANOMALIES
# ==============================

os.makedirs("outputs", exist_ok=True)

anomaly_output = anomalies[
    [
        "AEP_MW",
        "Rolling_Median",
        "Anomaly_Score"
    ]
].copy()

anomaly_output.to_csv(
    "outputs/anomalies.csv"
)


# ==============================
# VISUALIZATION
# ==============================

plt.figure(figsize=(15, 6))

plt.plot(
    series.index,
    series.values,
    label="Electricity Consumption",
    linewidth=0.7
)

plt.scatter(
    anomalies.index,
    anomalies["AEP_MW"],
    label="Detected Anomaly",
    s=25
)

plt.title(
    "Electricity Consumption Anomaly Detection"
)

plt.xlabel("Date")

plt.ylabel(
    "Electricity Consumption (MW)"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "outputs/anomaly_detection.png",
    dpi=300
)

plt.show()


# ==============================
# TOP 10 ANOMALIES
# ==============================

top_anomalies = anomalies.sort_values(
    "Anomaly_Score",
    ascending=False
).head(10)


print("\n===== TOP 10 ANOMALIES =====")

print(
    top_anomalies[
        [
            "AEP_MW",
            "Anomaly_Score"
        ]
    ]
)


print("\n===== FILES SAVED =====")

print("outputs/anomalies.csv")

print("outputs/anomaly_detection.png")

print("\nAnomaly detection completed successfully.")