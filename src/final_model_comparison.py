import pandas as pd
import matplotlib.pyplot as plt
import os


# ==========================================
# LOAD MODEL METRICS
# ==========================================

hourly_models = pd.read_csv(
    "outputs/model_comparison.csv"
)

daily_classical = pd.read_csv(
    "outputs/classical_model_metrics.csv"
)

prophet = pd.read_csv(
    "outputs/prophet_metrics.csv"
)


# ==========================================
# DISPLAY AVAILABLE COLUMNS
# ==========================================

print("Hourly model columns:", hourly_models.columns.tolist())
print("Daily classical columns:", daily_classical.columns.tolist())
print("Prophet columns:", prophet.columns.tolist())


# ==========================================
# STANDARDIZE METRIC COLUMN NAMES
# ==========================================

def standardize_metrics(df):

    df = df.copy()

    rename_map = {}

    for column in df.columns:

        name = column.strip().lower()

        if name in ["model", "models"]:
            rename_map[column] = "Model"

        elif "mae" in name:
            rename_map[column] = "MAE"

        elif "rmse" in name:
            rename_map[column] = "RMSE"

        elif "mape" in name:
            rename_map[column] = "MAPE"

    df = df.rename(columns=rename_map)

    return df


hourly_models = standardize_metrics(
    hourly_models
)

daily_classical = standardize_metrics(
    daily_classical
)

prophet = standardize_metrics(
    prophet
)


# ==========================================
# PREPARE HOURLY MODELS
# ==========================================

hourly_final = hourly_models[
    ["Model", "MAE", "RMSE", "MAPE"]
].copy()

hourly_final["Frequency"] = "Hourly"


# ==========================================
# PREPARE DAILY CLASSICAL MODELS
# ==========================================

daily_classical_final = daily_classical[
    ["Model", "MAE", "RMSE", "MAPE"]
].copy()

daily_classical_final["Frequency"] = "Daily"


# ==========================================
# PREPARE PROPHET
# ==========================================

prophet_final = prophet[
    ["Model", "MAE", "RMSE", "MAPE"]
].copy()

prophet_final["Frequency"] = "Daily"


# ==========================================
# COMBINE ALL MODELS
# ==========================================

final_comparison = pd.concat(
    [
        hourly_final,
        daily_classical_final,
        prophet_final
    ],
    ignore_index=True
)


final_comparison = final_comparison[
    [
        "Model",
        "Frequency",
        "MAE",
        "RMSE",
        "MAPE"
    ]
]


# ==========================================
# ROUND VALUES
# ==========================================

final_comparison["MAE"] = final_comparison[
    "MAE"
].round(2)

final_comparison["RMSE"] = final_comparison[
    "RMSE"
].round(2)

final_comparison["MAPE"] = final_comparison[
    "MAPE"
].round(2)


# ==========================================
# DISPLAY FINAL RESULTS
# ==========================================

print()
print("==========================================")
print("        FINAL MODEL COMPARISON")
print("==========================================")

print(
    final_comparison.to_string(
        index=False
    )
)


# ==========================================
# SAVE FINAL CSV
# ==========================================

os.makedirs(
    "outputs",
    exist_ok=True
)

final_comparison.to_csv(
    "outputs/FINAL_model_comparison.csv",
    index=False
)


# ==========================================
# CREATE COMPARISON GRAPH
# ==========================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(18, 6)
)


# ==========================================
# MAE
# ==========================================

axes[0].bar(
    final_comparison["Model"],
    final_comparison["MAE"]
)

axes[0].set_title(
    "MAE Comparison"
)

axes[0].set_ylabel(
    "Mean Absolute Error"
)

axes[0].tick_params(
    axis="x",
    rotation=45
)


# ==========================================
# RMSE
# ==========================================

axes[1].bar(
    final_comparison["Model"],
    final_comparison["RMSE"]
)

axes[1].set_title(
    "RMSE Comparison"
)

axes[1].set_ylabel(
    "Root Mean Squared Error"
)

axes[1].tick_params(
    axis="x",
    rotation=45
)


# ==========================================
# MAPE
# ==========================================

axes[2].bar(
    final_comparison["Model"],
    final_comparison["MAPE"]
)

axes[2].set_title(
    "MAPE Comparison"
)

axes[2].set_ylabel(
    "MAPE (%)"
)

axes[2].tick_params(
    axis="x",
    rotation=45
)


# ==========================================
# SAVE GRAPH
# ==========================================

plt.suptitle(
    "SmartPower - Final Forecast Model Comparison",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "outputs/FINAL_model_comparison.png",
    dpi=300
)

plt.show()


# ==========================================
# COMPLETION
# ==========================================

print()
print("==========================================")
print("FILES SAVED")
print("==========================================")

print(
    "outputs/FINAL_model_comparison.csv"
)

print(
    "outputs/FINAL_model_comparison.png"
)

print()
print(
    "Final model comparison completed successfully."
)