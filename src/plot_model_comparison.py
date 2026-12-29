
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results"
PLOT_DIR = RESULTS_DIR / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Load model comparison results
data = pd.read_csv(
    RESULTS_DIR / "baseline_model_comparison.csv"
)

metrics = ["MAE", "RMSE", "R2"]
targets = ["u", "v", "p"]

models = [
    "Linear Regression",
    "Random Forest",
    "XGBoost"
]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

x = np.arange(len(targets))
width = 0.25

for i, metric in enumerate(metrics):

    for j, model in enumerate(models):

        values = []

        for target in targets:
            row = data[
                (data["Model"] == model) &
                (data["Target"] == target)
            ]

            values.append(row[metric].iloc[0])

        axes[i].bar(
            x + (j - 1) * width,
            values,
            width,
            label=model
        )

    axes[i].set_title(metric, fontsize=13)
    axes[i].set_xticks(x)
    axes[i].set_xticklabels(
        ["U Velocity", "V Velocity", "Pressure"]
    )
    axes[i].set_ylabel(metric)
    axes[i].grid(axis="y", alpha=0.3)
    axes[i].legend(fontsize=8)

fig.suptitle(
    "Linear Regression vs Random Forest vs XGBoost",
    fontsize=15
)

plt.tight_layout()

output_path = PLOT_DIR / "baseline_model_comparison.png"

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()

print("Comparison visualization saved:", output_path)
