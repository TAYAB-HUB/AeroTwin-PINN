from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "results"
    / "data_efficiency_results.csv"
)

PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Load experiment results
df = pd.read_csv(DATA_PATH)

targets = ["u", "v", "p"]

models = [
    "Linear Regression",
    "Random Forest",
    "XGBoost"
]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, target in zip(axes, targets):

    target_data = df[df["Target"] == target]

    for model in models:

        model_data = target_data[
            target_data["Model"] == model
        ].sort_values("Training_Percentage")

        ax.plot(
            model_data["Training_Percentage"],
            model_data["R2"],
            marker="o",
            linewidth=2,
            label=model
        )

    ax.axhline(
        y=0,
        linestyle="--",
        linewidth=1
    )

    ax.set_title(f"Prediction of {target}")
    ax.set_xlabel("Training Data Used (%)")
    ax.set_ylabel("R² Score")
    ax.set_xticks([10, 25, 50, 100])
    ax.grid(True)
    ax.legend()

fig.suptitle(
    "AeroTwin - Data Efficiency by Prediction Target",
    fontsize=15
)

plt.tight_layout()

output_path = PLOTS_DIR / "data_efficiency_by_target.png"

plt.savefig(output_path, dpi=300)
plt.show()

print("Graph saved successfully:", output_path)