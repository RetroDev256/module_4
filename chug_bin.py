import os
import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# =========================
# Load CSV
# =========================
df = pd.read_csv("data/bikes.csv")

os.makedirs("plots", exist_ok=True)

if "holiday" not in df.columns:
    raise ValueError("Column 'holiday' not found in dataset.")

numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

# Optional: remove holiday if you don't want it histogrammed
# numeric_cols.remove("holiday")

for col in numeric_cols:
    values = df[col].values

    # Remove non-finite values
    values = values[np.isfinite(values)]
    if len(values) == 0:
        continue

    plt.figure(figsize=(8, 6), dpi=300)

    # Create binned frequency histogram
    plt.hist(values, bins=256)

    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.title(f"Binned Frequency Map of {col}")

    filename = f"plots/{col}_histogram.png"
    plt.savefig(filename, bbox_inches="tight")
    plt.close()

print("All histograms saved in ./plots/")