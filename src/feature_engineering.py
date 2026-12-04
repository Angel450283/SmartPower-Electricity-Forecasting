import pandas as pd
import os

# Load cleaned dataset
df = pd.read_csv("outputs/AEP_cleaned_hourly.csv")

# Convert Datetime column
df["Datetime"] = pd.to_datetime(df["Datetime"])

# Set Datetime as index
df = df.set_index("Datetime")

# ==============================
# TIME-BASED FEATURES
# ==============================

df["hour"] = df.index.hour
df["day_of_week"] = df.index.dayofweek
df["day"] = df.index.day
df["month"] = df.index.month
df["year"] = df.index.year
df["week_of_year"] = df.index.isocalendar().week.astype(int)

# ==============================
# LAG FEATURES
# ==============================

# Previous hour
df["lag_1"] = df["AEP_MW"].shift(1)

# Same hour previous day
df["lag_24"] = df["AEP_MW"].shift(24)

# Same hour previous week
df["lag_168"] = df["AEP_MW"].shift(168)

# ==============================
# ROLLING FEATURES
# ==============================

# Previous 24-hour average
df["rolling_mean_24"] = df["AEP_MW"].shift(1).rolling(24).mean()

# Previous 7-day average
df["rolling_mean_168"] = df["AEP_MW"].shift(1).rolling(168).mean()

# ==============================
# REMOVE ROWS CREATED BY LAGGING
# ==============================

df = df.dropna()

# ==============================
# SAVE FEATURE-ENGINEERED DATA
# ==============================

os.makedirs("outputs", exist_ok=True)

df.to_csv("outputs/AEP_features.csv")

# ==============================
# DISPLAY RESULTS
# ==============================

print("===== FEATURE ENGINEERING COMPLETED =====")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nFeatures created:")
print(list(df.columns))

print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isna().sum())

print("\n===== FILE SAVED =====")
print("outputs/AEP_features.csv")