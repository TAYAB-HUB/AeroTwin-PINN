
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "cylinder_wake_train_test.npz"
)

RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

TRAINING_PERCENTAGES = [10, 25, 50, 100]
RANDOM_SEED = 42


def load_data():
    with np.load(DATA_PATH) as data:
        X_train = data["X_train"].copy()
        X_test = data["X_test"].copy()
        y_train = data["y_train"].copy()
        y_test = data["y_test"].copy()

    return X_train, X_test, y_train, y_test


def build_models():
    return {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=50,
            max_depth=15,
            min_samples_leaf=5,
            max_features=1.0,
            n_jobs=-1,
            random_state=42
        ),

        "XGBoost": XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            tree_method="hist",
            n_jobs=-1,
            random_state=42
        )
    }


def main():
    print("AEROTWIN - DATA EFFICIENCY EXPERIMENT")
    print("------------------------------------")

    X_train, X_test, y_train, y_test = load_data()

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Generate one fixed random ordering.
    # Every model receives the same subset at each percentage.
    rng = np.random.default_rng(RANDOM_SEED)
    indices = rng.permutation(len(X_train))

    results = []

    for percentage in TRAINING_PERCENTAGES:

        sample_count = int(
            len(X_train) * percentage / 100
        )

        selected_indices = indices[:sample_count]

        X_subset = X_train[selected_indices]
        y_subset = y_train[selected_indices]

        # Fit scaler only on the selected training subset.
        scaler = StandardScaler()

        X_subset_scaled = scaler.fit_transform(X_subset)
        X_test_scaled = scaler.transform(X_test)

        print(f"\n{'=' * 45}")
        print(f"Training data: {percentage}% ({sample_count:,} rows)")
        print(f"{'=' * 45}")

        for model_name, model in build_models().items():

            print(f"\nTraining {model_name}...")

            start_time = time.time()

            model.fit(X_subset_scaled, y_subset)

            training_time = time.time() - start_time

            predictions = model.predict(X_test_scaled)

            # Calculate metrics separately for u, v and p.
            for target_index, target_name in enumerate(
                ["u", "v", "p"]
            ):
                actual = y_test[:, target_index]
                predicted = predictions[:, target_index]

                mse = mean_squared_error(actual, predicted)
                rmse = np.sqrt(mse)
                r2 = r2_score(actual, predicted)

                results.append({
                    "Training_Percentage": percentage,
                    "Training_Samples": sample_count,
                    "Model": model_name,
                    "Target": target_name,
                    "MSE": mse,
                    "RMSE": rmse,
                    "R2": r2,
                    "Training_Time_Seconds": training_time
                })

            print(
                f"{model_name} completed in "
                f"{training_time:.2f} seconds"
            )

    # Save detailed experiment results.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)

    csv_path = RESULTS_DIR / "data_efficiency_results.csv"
    results_df.to_csv(csv_path, index=False)

    # Average R2 across u, v and p for each model and data size.
    summary = (
        results_df
        .groupby(
            ["Training_Percentage", "Training_Samples", "Model"],
            as_index=False
        )["R2"]
        .mean()
    )

    summary_path = RESULTS_DIR / "data_efficiency_summary.csv"
    summary.to_csv(summary_path, index=False)

    # Plot average R2 against training-data percentage.
    plt.figure(figsize=(10, 6))

    for model_name in summary["Model"].unique():

        model_data = summary[
            summary["Model"] == model_name
        ]

        plt.plot(
            model_data["Training_Percentage"],
            model_data["R2"],
            marker="o",
            linewidth=2,
            label=model_name
        )

    plt.xlabel("Training Data Used (%)")
    plt.ylabel("Average R² Score (u, v, p)")
    plt.title("AeroTwin - Data Efficiency Comparison")
    plt.xticks(TRAINING_PERCENTAGES)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    graph_path = PLOTS_DIR / "data_efficiency_comparison.png"

    plt.savefig(graph_path, dpi=300)
    plt.show()

    print("\nDATA EFFICIENCY EXPERIMENT COMPLETED")
    print("Detailed results:", csv_path)
    print("Summary results:", summary_path)
    print("Graph:", graph_path)


if __name__ == "__main__":
    main()
