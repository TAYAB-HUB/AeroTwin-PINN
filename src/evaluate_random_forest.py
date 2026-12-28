
"""
AeroTwin - Random Forest Model Evaluation
Member 3: ML and Backend
Calculate evaluation metrics
"""

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREDICTION_PATH = (
    PROJECT_ROOT / "results" / "random_forest_predictions.npz"
)

RESULTS_DIR = PROJECT_ROOT / "results"


def load_predictions():

    if not PREDICTION_PATH.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {PREDICTION_PATH}"
        )

    with np.load(PREDICTION_PATH) as data:
        y_true = data["y_true"].copy()
        y_pred = data["y_pred"].copy()

    if y_true.shape != y_pred.shape:
        raise ValueError("Actual and predicted shapes do not match.")

    if y_true.ndim != 2 or y_true.shape[1] != 3:
        raise ValueError("Expected three output variables: u, v, p.")

    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Non-finite values found in predictions.")

    return y_true, y_pred


def calculate_metrics(y_true, y_pred):

    target_names = ["u", "v", "p"]
    results = []

    for index, target in enumerate(target_names):

        actual = y_true[:, index]
        predicted = y_pred[:, index]

        mae = mean_absolute_error(actual, predicted)
        mse = mean_squared_error(actual, predicted)
        rmse = np.sqrt(mse)
        r2 = r2_score(actual, predicted)

        results.append({
            "Target": target,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2
        })

    return pd.DataFrame(results)


def main():

    print("AEROTWIN - RANDOM FOREST EVALUATION")
    print("------------------------------------")

    y_true, y_pred = load_predictions()

    print("\nActual values shape:", y_true.shape)
    print("Predicted values shape:", y_pred.shape)

    metrics_df = calculate_metrics(y_true, y_pred)

    print("\nRANDOM FOREST MODEL PERFORMANCE")
    print(metrics_df.to_string(index=False))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RESULTS_DIR / "random_forest_metrics.csv"

    metrics_df.to_csv(output_path, index=False)

    print("\nMetrics saved successfully!")
    print("File:", output_path)

    print("\nRandom Forest evaluation completed!")


if __name__ == "__main__":
    main()
