import os
import itertools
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
# Load CSV
# =========================
df = pd.read_csv("data/bikes.csv")

os.makedirs("plots", exist_ok=True)

if "holiday" not in df.columns:
    raise ValueError("Column 'holiday' not found in dataset.")

numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
pairs = itertools.permutations(numeric_cols, 2)

holiday_mask = df["holiday"] == 1
nonholiday_mask = df["holiday"] == 0

for x_col, y_col in pairs:
    x = df[x_col].values
    y = df[y_col].values

    colors = np.where(holiday_mask, "red", "blue")

    plt.figure(figsize=(8, 6), dpi=300)
    plt.scatter(x, y, s=4, alpha=0.2, c=colors)

    # Compute x domain safely
    finite_mask = np.isfinite(x)
    if not finite_mask.any():
        plt.close()
        continue

    x_min = np.nanmin(x)
    x_max = np.nanmax(x)
    x_fit = np.linspace(x_min, x_max, 200)

    # ---- Overall fit ----
    fit_all = safe_polyfit(x, y)
    if fit_all:
        m_all, b_all = fit_all
        plt.plot(x_fit, m_all * x_fit + b_all, color="yellow", linewidth=2.5)

    # ---- Holiday fit ----
    fit_h = safe_polyfit(x[holiday_mask], y[holiday_mask])
    if fit_h:
        m_h, b_h = fit_h
        plt.plot(x_fit, m_h * x_fit + b_h, color="red", linewidth=2)

    # ---- Non-holiday fit ----
    fit_nh = safe_polyfit(x[nonholiday_mask], y[nonholiday_mask])
    if fit_nh:
        m_nh, b_nh = fit_nh
        plt.plot(x_fit, m_nh * x_fit + b_nh, color="blue", linewidth=2)

    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(f"{y_col} vs {x_col}")

    filename = f"plots/{y_col}_vs_{x_col}.png"
    plt.savefig(filename, bbox_inches="tight")
    plt.close()

print("All plots saved in ./plots/")