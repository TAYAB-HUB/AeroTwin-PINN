
"""
AeroTwin - Baseline Prediction Visualizations
Actual vs Predicted and Error Analysis
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# 1. Define paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREDICTION_PATH = (
    PROJECT_ROOT / "results" / "linear_regression_predictions.npz"
)

PLOT_DIR = PROJECT_ROOT / "results" / "plots"


# 2. Load predictions
def load_predictions():

    if not PREDICTION_PATH.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {PREDICTION_PATH}"
        )

    with np.load(PREDICTION_PATH) as data:
        y_true = data["y_true"].copy()
        y_pred = data["y_pred"].copy()

    if y_true.shape != y_pred.shape or y_true.shape[1] != 3:
        raise ValueError("Unexpected prediction array dimensions.")

    return y_true, y_pred


# 3. Generate plots
def create_visualizations(y_true, y_pred):

    target_names = ["u", "v", "p"]

    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # Select a reproducible sample for readable scatter plots
    rng = np.random.default_rng(42)
    sample_size = min(5000, len(y_true))
    sample_indices = rng.choice(
        len(y_true), size=sample_size, replace=False
    )

    for index, target in enumerate(target_names):

        actual = y_true[:, index]
        predicted = y_pred[:, index]

        # Sample actual and predicted values
        actual_sample = actual[sample_indices]
        predicted_sample = predicted[sample_indices]

        # ------------------------------------------
        # Actual vs Predicted plot
        # ------------------------------------------

        plt.figure(figsize=(7, 6))

        plt.scatter(
            actual_sample,
            predicted_sample,
            alpha=0.3,
            s=10,
            label="Predictions"
        )

        lower = min(actual_sample.min(), predicted_sample.min())
        upper = max(actual_sample.max(), predicted_sample.max())

        plt.plot(
            [lower, upper],
            [lower, upper],
            linestyle="--",
            label="Ideal prediction"
        )

        plt.xlabel(f"Actual {target}")
        plt.ylabel(f"Predicted {target}")
        plt.title(f"Actual vs Predicted - {target}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            PLOT_DIR / f"actual_vs_predicted_{target}.png",
            dpi=150
        )
        plt.close()

        # ------------------------------------------
        # Residual distribution plot
        # ------------------------------------------

        residuals = actual - predicted

        plt.figure(figsize=(7, 5))

        plt.hist(
            residuals,
            bins=50,
            edgecolor="black"
        )

        plt.axvline(
            0,
            linestyle="--",
            label="Zero error"
        )

        plt.xlabel("Residual (Actual - Predicted)")
        plt.ylabel("Frequency")
        plt.title(f"Residual Distribution - {target}")
        plt.legend()
        plt.grid(alpha=0.2)
        plt.tight_layout()

        plt.savefig(
            PLOT_DIR / f"residual_distribution_{target}.png",
            dpi=150
        )
        plt.close()

        print(f"Generated plots for target: {target}")


# 4. Main function
def main():

    print("AEROTWIN - BASELINE VISUALIZATION")
    print("---------------------------------")

    y_true, y_pred = load_predictions()

    print("Actual values:", y_true.shape)
    print("Predicted values:", y_pred.shape)

    create_visualizations(y_true, y_pred)

    print("\nAll visualizations saved successfully!")
    print("Plot folder:", PLOT_DIR)

    print("\n Visualization completed!")


if __name__ == "__main__":
    main()
