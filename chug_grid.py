import os
import itertools
import math
import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import LinAlgError


# =========================
# Safe linear regression
# =========================
def safe_polyfit(x, y):
    # Remove non-finite values
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    # Need at least 2 points
    if len(x) < 2:
        return None

    # Need at least 2 unique x values
    if np.unique(x).size < 2:
        return None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", np.exceptions.RankWarning)
            m, b = np.polyfit(x, y, 1)
        return m, b
    except LinAlgError:
        return None


# =========================
# Load Data
# =========================
df = pd.read_csv("data/bikes.csv")

if "holiday" not in df.columns:
    raise ValueError("Column 'holiday' not found in dataset.")

# Only numeric columns
numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

# All ordered permutations
pairs = list(itertools.permutations(numeric_cols, 2))
total = len(pairs)

# =========================
# Grid sizing
# =========================
cols = math.ceil(math.sqrt(total))
rows = math.ceil(total / cols)

# Big figure
plt.figure(figsize=(cols * 4, rows * 4), dpi=300)

holiday_mask = df["holiday"] == 1
nonholiday_mask = df["holiday"] == 0

# =========================
# Plot loop
# =========================
for idx, (x_col, y_col) in enumerate(pairs, 1):

    plt.subplot(rows, cols, idx)

    x = df[x_col].values
    y = df[y_col].values

    # Color points by holiday
    colors = np.where(holiday_mask, "red", "blue")
    plt.scatter(x, y, s=3, alpha=0.2, c=colors)

    # Fit line domain
    if np.isfinite(x).any():
        x_min, x_max = np.nanmin(x), np.nanmax(x)
        x_fit = np.linspace(x_min, x_max, 200)
    else:
        continue

    # ---- Overall fit (yellow) ----
    fit_all = safe_polyfit(x, y)
    if fit_all:
        m_all, b_all = fit_all
        plt.plot(x_fit, m_all * x_fit + b_all, color="#FFFF00", linewidth=1.5)

    # ---- Holiday fit (red) ----
    fit_h = safe_polyfit(x[holiday_mask], y[holiday_mask])
    if fit_h:
        m_h, b_h = fit_h
        plt.plot(x_fit, m_h * x_fit + b_h, color="red", linewidth=1)

    # ---- Non-holiday fit (blue) ----
    fit_nh = safe_polyfit(x[nonholiday_mask], y[nonholiday_mask])
    if fit_nh:
        m_nh, b_nh = fit_nh
        plt.plot(x_fit, m_nh * x_fit + b_nh, color="blue", linewidth=1)

    plt.title(f"{y_col} vs {x_col}", fontsize=7)
    plt.xticks([])
    plt.yticks([])


# =========================
# Save output
# =========================
os.makedirs("plots", exist_ok=True)
plt.tight_layout()
plt.savefig("plots/all_permutations_grid.png", bbox_inches="tight")
plt.close()

print("Saved grid image to plots/all_permutations_grid.png")