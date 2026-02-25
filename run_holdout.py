import matplotlib.pyplot as plt
import tensorflow as tf
import seaborn as sns
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import root_mean_squared_error, r2_score

# ------------------ LOAD MODEL + SCALERS ------------------

model = tf.keras.models.load_model("bike_model.keras")
X_norm = joblib.load("X_scaler.pkl")
y_norm = joblib.load("y_scaler.pkl")

# ------------------ LOAD HOLDOUT CSVs ------------------

# features only (no target)
holdout_df = pd.read_csv("data/holdout_mini.csv")

# true answers
answers_df = pd.read_csv("data/holdout_mini_answers.csv")

# ------------------ SAME PREPROCESSING ------------------

holdout_df["dteday"] = pd.to_datetime(holdout_df["dteday"], format="%m/%d/%Y")
holdout_df["day_of_year"] = holdout_df["dteday"].dt.dayofyear - 1
holdout_df["day_of_week"] = holdout_df["dteday"].dt.dayofweek
holdout_df["year"] = holdout_df["dteday"].dt.year

holdout_df["wd_sin"] = np.sin(2 * np.pi * holdout_df["day_of_week"] / 7)
holdout_df["wd_cos"] = np.cos(2 * np.pi * holdout_df["day_of_week"] / 7)

holdout_df["yd_sin"] = np.sin(2 * np.pi * holdout_df["day_of_year"] / 365.2425)
holdout_df["yd_cos"] = np.cos(2 * np.pi * holdout_df["day_of_year"] / 365.2425)

holdout_df["hr_sin"] = np.sin(2 * np.pi * holdout_df["hr"] / 24)
holdout_df["hr_cos"] = np.cos(2 * np.pi * holdout_df["hr"] / 24)

X_holdout = holdout_df[[
    "yd_sin", "yd_cos", "day_of_year",
    "wd_sin", "wd_cos", "day_of_week",
    "hr_sin", "hr_cos", "hr",
    "weathersit",
    "workingday",
    "windspeed",
    "holiday",
    "season",
    "temp_c",
    "year",
    "hum",
]]

# ------------------ SCALE FEATURES ------------------

X_scaled = X_norm.transform(X_holdout)

# ------------------ RUN MODEL ------------------

y_pred_scaled = model.predict(X_scaled)
y_pred = y_norm.inverse_transform(y_pred_scaled).flatten()

# ------------------ LOAD TRUE TARGET ------------------

y_true = (answers_df["casual"] + answers_df["registered"]).to_numpy()

# ------------------ METRIC CALCULATIONS ------------------

rmse = root_mean_squared_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)

print("RMSE on mini holdout:", rmse)
print("R2 on mini holdout:", r2)

# ------------------ OPTIONAL: SAVE PREDICTIONS ------------------


pred_out = pd.DataFrame({
    "predicted": y_pred,
    "true_total": y_true
})
pred_out.to_csv("data/holdout_predictions.csv", index=False)
print("Saved predictions to 'data/holdout_predictions.csv'")

# Plotting predictions
plt.figure(figsize=(8, 8), dpi=512)
pred = pd.DataFrame({"actual": y_true, "predicted": y_pred})
pred["difference"] = pred["actual"] - pred["predicted"]
sns.scatterplot(data=pred, x="actual", y="predicted", alpha=0.75)
min_val = min(pred["actual"].min(), pred["predicted"].min())
max_val = max(pred["actual"].max(), pred["predicted"].max())
plt.plot([min_val, max_val], [min_val, max_val], 'r')
plt.title("HOLDOUT - Predicted vs Actual Demand")
plt.ylabel("Predicted")
plt.xlabel("Actual")

plt.tight_layout()
plt.savefig("holdout_results.png", dpi=512, bbox_inches="tight")
plt.close()
