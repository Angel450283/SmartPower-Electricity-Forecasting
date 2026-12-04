import pandas as pd
import numpy as np
import os

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout


# ==============================
# LOAD CLEANED DATA
# ==============================

df = pd.read_csv("outputs/AEP_cleaned_hourly.csv")

df["Datetime"] = pd.to_datetime(df["Datetime"])

df = df.sort_values("Datetime")

df = df.set_index("Datetime")

series = df["AEP_MW"].values.reshape(-1, 1)


# ==============================
# TRAIN-TEST SPLIT
# ==============================

split_index = int(len(series) * 0.8)

train = series[:split_index]
test = series[split_index:]


print("===== LSTM FORECASTING =====")
print("Total observations:", len(series))
print("Training observations:", len(train))
print("Testing observations:", len(test))


# ==============================
# SCALE DATA
# ==============================

scaler = MinMaxScaler()

train_scaled = scaler.fit_transform(train)

test_scaled = scaler.transform(test)


# ==============================
# CREATE SEQUENCES
# ==============================

sequence_length = 24


def create_sequences(data, sequence_length):
    X = []
    y = []

    for i in range(sequence_length, len(data)):
        X.append(data[i - sequence_length:i, 0])
        y.append(data[i, 0])

    return np.array(X), np.array(y)


X_train, y_train = create_sequences(
    train_scaled,
    sequence_length
)


# For testing, include the last 24 training observations
# so the first test prediction has previous-hour context.

test_with_history = np.concatenate(
    (train_scaled[-sequence_length:], test_scaled)
)

X_test, y_test = create_sequences(
    test_with_history,
    sequence_length
)


# Reshape for LSTM:
# samples, time steps, features

X_train = X_train.reshape(
    X_train.shape[0],
    X_train.shape[1],
    1
)

X_test = X_test.reshape(
    X_test.shape[0],
    X_test.shape[1],
    1
)


print("Training sequences:", X_train.shape)
print("Testing sequences:", X_test.shape)


# ==============================
# BUILD LSTM MODEL
# ==============================

print("\nBuilding LSTM model...")

model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(sequence_length, 1)),
    Dropout(0.2),

    LSTM(32),
    Dropout(0.2),

    Dense(1)
])


model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)


# ==============================
# TRAIN MODEL
# ==============================

print("\nTraining LSTM model...")

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)


# ==============================
# PREDICTION
# ==============================

predicted_scaled = model.predict(
    X_test,
    verbose=0
)


# Convert predictions back to MW
forecast = scaler.inverse_transform(
    predicted_scaled
).flatten()

actual = scaler.inverse_transform(
    y_test.reshape(-1, 1)
).flatten()


# ==============================
# EVALUATION
# ==============================

mae = mean_absolute_error(
    actual,
    forecast
)

rmse = np.sqrt(
    mean_squared_error(actual, forecast)
)

mape = np.mean(
    np.abs((actual - forecast) / actual)
) * 100


print("\n===== LSTM RESULTS =====")
print("MAE :", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("MAPE:", round(mape, 2), "%")


# ==============================
# SAVE RESULTS
# ==============================

os.makedirs("outputs", exist_ok=True)


results = pd.DataFrame({
    "Datetime": df.index[split_index:],
    "Actual": actual,
    "LSTM_Forecast": forecast
})


results.to_csv(
    "outputs/lstm_results.csv",
    index=False
)


# Save trained model
model.save(
    "outputs/lstm_model.keras"
)


print("\n===== FILES SAVED =====")
print("outputs/lstm_results.csv")
print("outputs/lstm_model.keras")