import matplotlib.pyplot as plt
import tensorflow as tf
import seaborn as sns
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Dropout, Dense
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import Sequential
from tensorflow import keras

# Try to make this reproducible
SEED = 42
os.environ["TF_DETERMINISTIC_OPS"] = "1"
tf.keras.utils.set_random_seed(SEED)

# List out GPUs this can run on
print(tf.__version__)
print("Built with CUDA:", tf.test.is_built_with_cuda())
print("GPUs:", tf.config.list_physical_devices('GPU'))

# LOAD THE TRAINING DATA
df = pd.read_csv("data/bikes.csv")

# ----------------------------------------------------------- PREPARATION STEPS

"""
BIKES INFORMATION (record count 112474):
- hr: hour of the day, discrete from 0.0 to 23.0 (should be circular)
- registered: the number of registered users (could be commuters)
- dteday: date time in format m/d/y (not padded to mm/dd/yyyy)
- feels_like_c: temp_c but with wind chill factor (piecewise)
- casual: the number of casual users (could be tourists)
- temp_c: the actual temperature in celsius
- hum: humidity in range 0 to 1
- windspeed: speed of the wind
- weathersit: 1/2/3/4 quality
- workingday: boolean 0 1
- season: 1/2/3/4 season
- holiday: boolean 0 1
"""

# Extract year and month from the dteday column
df["dteday"] = pd.to_datetime(df["dteday"], format="%m/%d/%Y")
df["day_of_year"] = df["dteday"].dt.dayofyear - 1
df["day_of_week"] = df["dteday"].dt.dayofweek
df["year"] = df["dteday"].dt.year

# Normalize day_of_week by sine and cosine (for circular encoding)
df["wd_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
df["wd_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

# Normalize day_of_year by sine and cosine (for circular encoding)
df["yd_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.2425)
df["yd_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.2425)

# Normalize hr by sine and cosine (for circular encoding)
df["hr_sin"] = np.sin(2 * np.pi * df["hr"] / 24)
df["hr_cos"] = np.cos(2 * np.pi * df["hr"] / 24)

# GET THE TARGET VARIABLE
y = df["casual"] + df["registered"]
# GET THE TRAINING ATTRIBUTE VARIABLES
X = df[[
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

# GET THE TRAINING AND TESTING DATA SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, shuffle=True,
)

# fit scaler on training data
X_norm = MinMaxScaler().fit(X_train)
# transform training data
X_train = X_norm.transform(X_train)
# transform testing data
X_test = X_norm.transform(X_test)

# # fit scalar on target data
y_norm = MinMaxScaler()
# transform training data
y_train_array = y_train.to_numpy().reshape(-1,1)
y_train = y_norm.fit_transform(y_train_array)

# Save scalers
joblib.dump(X_norm, "X_scaler.pkl")
joblib.dump(y_norm, "y_scaler.pkl")

# -------------------------------------------------------------- TRAINING STEPS

model = Sequential([
    Dense(64, activation='swish'),
    Dropout(0.2),
    Dense(128, activation='swish'),
    Dense(32, activation='swish'),
    Dense(1, activation='relu')
])

model.compile(
    loss=tf.keras.losses.Huber(),
    optimizer='adam',
    metrics=['mse'],
)

callback = keras.callbacks.EarlyStopping(
    restore_best_weights=True,
    monitor='val_mse',
    patience=50,
)


"""
THINGS THAT WORKED:
- shuffling the input before splitting into training and testing data
- running with an extremely large batch size to smooth things out
- keeping the minimal viable network with a small dropout layer
- extracting the month from the dteday column to test on
- adding circular encoded year day, week day, and hour
- setting seeds for everything helped with testing
- adding (minmaxscaled) year to the training data
- increasing early stopping callback patience
- removing dropout layers from the network
- changing the last node to ReLU
"""

# After switching to batch size 256:
# RMSE: 196.08741760253906
# R2: 0.7309172749519348

# After switching to batch size 65536:
# RMSE: 181.74969482421875
# R2: 0.7688287496566772

# After shuffling input before splitting
# RMSE: 157.99290466308594
# R2: 0.7876682281494141

# After reducing the dropout to 0.05
# RMSE: 155.5413055419922
# R2: 0.7942067384719849

# After adding year into the data
# RMSE: 84.48513793945312
# R2: 0.9392843842506409

# After adding season into the data
# RMSE: 79.43029022216797
# R2: 0.9463323950767517

# After circular encoding hour
# RMSE: 78.65479278564453
# R2: 0.9473752379417419

# After month -> circular year day
# RMSE: 76.30364990234375
# R2: 0.9504743218421936

# After circular encoding week day
# RMSE: 69.75678253173828
# R2: 0.9586083889007568

# After removing workingday
    # REVERTED - WORSE RESULT

# After removing season
    # SKIPPED, DUE TO workingday
# After adding feels_like_c
    # REVERTED - WORSE RESULT

# After adding hr, day_of_week, day_of_year
# RMSE: 68.7152328491211
# R2: 0.9598351716995239

# After removing dropout layer
# RMSE: 68.38969421386719
# R2: 0.9602148532867432

# After changing last node to relu
# RMSE: 68.1402587890625
# R2: 0.9605045318603516

# After one-hot encoding weathersit
    # REVERTED - WORSE RESULT
# Shift the date time by 4 hours
    # REVERTED - WORSE RESULT
# Add a column for windspeed < 5
    # REVERTED - WORSE RESULT
# After holiday data oversampling
    # REVERTED - WORSE RESULT
# Change neurons in each layer
    # REVERTED - WORSE RESULT
# Change huber loss to mse loss
    # REVERTED - WORSE RESULT
# Change validation split to 0.1
    # REVERTED - WORSE RESULT
# Log transform the target value
    # CANCELED - SUBOPTIMAL

# Introducing Dropout(0.1) (mini-holdout)
# RMSE on mini holdout: 140.51187133789062
# R2 on mini holdout: 0.8510359525680542

# Increasing dropout to 0.2
# RMSE on mini holdout: 140.26219177246094
# R2 on mini holdout: 0.851564884185791

# Disable shuffle on training / testing split
    # REVERTED - WORSE RESULT
# Dropping January to October
    # REVERTED - WORSE RESULT
# Training on time segmented data
    # REVERTED - WORSE RESULT
# Segmented shuffling of training data
    # REVERTED - WORSE RESULT

# Reducing early exit patience to 50
# RMSE on mini holdout: 137.77256774902344
# R2 on mini holdout: 0.8567874431610107

# Yeet the year 2020 'cause covid
# REVERTED - WORSE RESULT

# TODO: add day of the month

history = model.fit(
    X_train, y_train,
    callbacks=[callback],
    validation_split=0.3,
    batch_size=65536,
    shuffle=True,
    epochs=50000,
)

# Displaying training information
hist = pd.DataFrame(history.history)
hist = hist.reset_index()
print(hist)

# Plotting Training Curves
plt.figure(figsize=(16, 9), dpi=240)
plt.plot(hist.index, hist["loss"], label="Training Loss")
plt.plot(hist.index, hist["val_loss"], label="Validation Loss")
plt.title("Training and Validation Loss Over Epochs")
plt.ylabel("Loss (MSE)")
plt.xlabel("Epoch")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.savefig("training.png", dpi=240, bbox_inches="tight")
plt.close()

# Running through the model
y_pred = model.predict(X_test)
y_pred = y_norm.inverse_transform(y_pred).flatten()
y_true = y_test.to_numpy().flatten()

# Printing best model metrics
result = root_mean_squared_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)
print("RMSE:", result)
print("R2:", r2)

# Plotting predictions
plt.figure(figsize=(8, 8), dpi=512)
pred = pd.DataFrame({"actual": y_true, "predicted": y_pred})
pred["difference"] = pred["actual"] - pred["predicted"]
sns.scatterplot(data=pred, x="actual", y="predicted", alpha=0.25)
min_val = min(pred["actual"].min(), pred["predicted"].min())
max_val = max(pred["actual"].max(), pred["predicted"].max())
plt.plot([min_val, max_val], [min_val, max_val], 'r')
for p in [5, 25, 50, 75, 95]: # Percentile lines
    val = np.percentile(pred["actual"], p)
    plt.axvline(val, linestyle="--", alpha=0.5)
plt.title("Predicted vs Actual Demand")
plt.ylabel("Predicted")
plt.xlabel("Actual")

plt.tight_layout()
plt.savefig("results.png", dpi=512, bbox_inches="tight")
plt.close()

# Serialization / Deserialization of the model
model.save("bike_model.keras") # Serialize the model
# model = keras.models.load_model("bike_model.keras")
