import pandas as pd
import os

# Load original dataset
df = pd.read_csv("data/AEP_hourly.csv")

# Convert datetime
df["Datetime"] = pd.to_datetime(df["Datetime"])

# Sort by datetime
df = df.sort_values("Datetime")

print("===== ORIGINAL DATA =====")
print("Rows:", len(df))
print("Missing values:", df["AEP_MW"].isna().sum())
print("Duplicate timestamps:", df["Datetime"].duplicated().sum())

# Handle duplicate timestamps
# If the same timestamp appears more than once, take the average consumption
df = df.groupby("Datetime", as_index=False)["AEP_MW"].mean()

# Set datetime as index
df = df.set_index("Datetime")

# Create continuous hourly time series
df = df.resample("h").mean()

print("\n===== AFTER HOURLY RESAMPLING =====")
print("Rows:", len(df))
print("Missing hourly values:", df["AEP_MW"].isna().sum())

# Fill missing values using time interpolation
df["AEP_MW"] = df["AEP_MW"].interpolate(method="time")

# Check final data
print("\n===== CLEAN DATA =====")
print("Rows:", len(df))
print("Missing values:", df["AEP_MW"].isna().sum())
print("Start:", df.index.min())
print("End:", df.index.max())

# Save cleaned dataset
os.makedirs("outputs", exist_ok=True)

df.to_csv("outputs/AEP_cleaned_hourly.csv")

print("\n===== FILE SAVED =====")
print("outputs/AEP_cleaned_hourly.csv")