import pandas as pd
import numpy as np
import os
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
# ==============================
# LOAD FEATURE-ENGINEERED DATA
# ==============================
df = pd.read_csv("outputs/AEP_features.csv")
df["Datetime"] = pd.to_datetime(df["Datetime"])
df = df.sort_values("Datetime")
# ==============================
# FEATURES AND TARGET
# ==============================
features = [
    "hour",
    "day_of_week",
    "day",
    "month",
    "year",
    "week_of_year",
    "lag_1",
    "lag_24",
    "lag_168",
    "rolling_mean_24",
    "rolling_mean_168"
]
X = df[features]
y = df["AEP_MW"]
# ==============================
# TRAIN-TEST SPLIT
# ==============================
split_index = int(len(df) * 0.8)
X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]
print("===== XGBOOST FORECASTING =====")
print("Total observations:", len(df))
print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))
print(
    "Train period:",
    df["Datetime"].iloc[0],
    "to",
    df["Datetime"].iloc[split_index - 1]
)
print(
    "Test period:",
    df["Datetime"].iloc[split_index],
    "to",
    df["Datetime"].iloc[-1]
)
# ==============================
# XGBOOST MODEL
# ==============================
print("\nTraining XGBoost model...")
model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)
# ==============================
# PREDICTION
# ==============================
forecast = model.predict(X_test)
# ==============================
# EVALUATION
# ==============================
mae = mean_absolute_error(y_test, forecast)
rmse = np.sqrt(mean_squared_error(y_test, forecast))
mape = np.mean(
    np.abs((y_test.values - forecast) / y_test.values)
) * 100
print("\n===== XGBOOST RESULTS =====")
print("MAE :", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("MAPE:", round(mape, 2), "%")
# ==============================
# FEATURE IMPORTANCE
# ==============================
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})
importance = importance.sort_values(
    "Importance",
    ascending=False
)
print("\n===== FEATURE IMPORTANCE =====")
print(importance)
# ==============================
# SAVE FORECAST RESULTS
# ==============================
os.makedirs("outputs", exist_ok=True)
results = pd.DataFrame({
    "Datetime": df["Datetime"].iloc[split_index:],
    "Actual": y_test.values,
    "XGBoost_Forecast": forecast
})
results.to_csv(
    "outputs/xgboost_results.csv",
    index=False
)
# Save feature importance
importance.to_csv(
    "outputs/xgboost_feature_importance.csv",
    index=False
)
print("\n===== FILES SAVED =====")
print("outputs/xgboost_results.csv")
print("outputs/xgboost_feature_importance.csv")