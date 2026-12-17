
"""
AeroTwin - Cylinder Wake Baseline ML Pipeline
Member 3: ML and Backend
Build baseline model pipeline
"""

from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cylinder_wake_train_test.npz"
)

# 2. Load prepared training and testing data


def load_prepared_data():
    """Load the prepared Cylinder Wake dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found: {DATA_PATH}"
        )

    with np.load(DATA_PATH) as data:

        required_keys = [
            "X_train_scaled",
            "X_test_scaled",
            "y_train",
            "y_test"
        ]

        missing_keys = [
            key for key in required_keys if key not in data
        ]

        if missing_keys:
            raise ValueError(
                f"Missing dataset arrays: {missing_keys}"
            )

        X_train = data["X_train_scaled"].copy()
        X_test = data["X_test_scaled"].copy()
        y_train = data["y_train"].copy()
        y_test = data["y_test"].copy()

    # Basic dimension validation
    if X_train.shape[1] != 3 or X_test.shape[1] != 3:
        raise ValueError("Expected three input features: x, y, t.")

    if y_train.shape[1] != 3 or y_test.shape[1] != 3:
        raise ValueError("Expected three targets: u, v, p.")

    return X_train, X_test, y_train, y_test



# 3. Build the baseline ML pipeline


def build_baseline_pipeline():
    """
    Create an initial Linear Regression pipeline.

    Inputs: x, y, t
    Outputs: u, v, p

    Features are already scaled during Day 9.
    """

    pipeline = Pipeline([
        ("regressor", LinearRegression())
    ])

    return pipeline


# 4. Train and save the baseline model


def main():

    print("AEROTWIN - BASELINE MODEL TRAINING")
    print("-----------------------------------")

    # Load prepared data
    X_train, X_test, y_train, y_test = load_prepared_data()

    print("\nTraining data:", X_train.shape)
    print("Testing data:", X_test.shape)

    # Build the baseline pipeline
    baseline_pipeline = build_baseline_pipeline()

    # Train the model
    print("\nTraining Linear Regression model...")

    baseline_pipeline.fit(X_train, y_train)

    print("Model training completed successfully!")

    # Generate predictions on test data
    y_pred = baseline_pipeline.predict(X_test)

    print("\nPrediction completed successfully!")
    print("Prediction shape:", y_pred.shape)

    # Create output folders
    model_dir = PROJECT_ROOT / "model"
    results_dir = PROJECT_ROOT / "results"

    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save trained model
    model_path = model_dir / "linear_regression_baseline.pkl"

    joblib.dump(baseline_pipeline, model_path)

    # Save predictions for Day 12 evaluation
    prediction_path = results_dir / "linear_regression_predictions.npz"

    np.savez_compressed(
        prediction_path,
        y_true=y_test,
        y_pred=y_pred
    )

    print("\nSaved files:")
    print("Trained model:", model_path)
    print("Predictions:", prediction_path)

    print("\n Baseline model training completed!")


if __name__ == "__main__":
    main()
