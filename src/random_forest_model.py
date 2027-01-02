
"""
AeroTwin - Cylinder Wake Random Forest Model
Member 3: Baseline ML and Evaluation
"""

from pathlib import Path
import time
import joblib
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "cylinder_wake_train_test.npz"
)


def load_prepared_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    with np.load(DATA_PATH) as data:
        X_train = data["X_train_scaled"].copy()
        X_test = data["X_test_scaled"].copy()
        y_train = data["y_train"].copy()
        y_test = data["y_test"].copy()

    return X_train, X_test, y_train, y_test


def main():

    print("AEROTWIN - RANDOM FOREST TRAINING")
    print("----------------------------------")

    X_train, X_test, y_train, y_test = load_prepared_data()

    print("Training data:", X_train.shape)
    print("Testing data:", X_test.shape)

    # Start with a manageable configuration.
    model = RandomForestRegressor(
        n_estimators=50,
        max_depth=15,
        min_samples_leaf=5,
        max_features=1.0,
        n_jobs=-1,
        random_state=42,
        verbose=1
    )

    print("\nTraining Random Forest model...")
    start_time = time.time()

    model.fit(X_train, y_train)

    elapsed_time = time.time() - start_time

    print("\nTraining completed!")
    print(f"Training time: {elapsed_time:.2f} seconds")

    print("\nGenerating test predictions...")
    y_pred = model.predict(X_test)

    print("Prediction shape:", y_pred.shape)

    model_dir = PROJECT_ROOT / "model"
    results_dir = PROJECT_ROOT / "results"

    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "random_forest_baseline.pkl"
    prediction_path = results_dir / "random_forest_predictions.npz"

    joblib.dump(model, model_path)

    np.savez_compressed(
        prediction_path,
        y_true=y_test,
        y_pred=y_pred
    )

    print("\nSaved model:", model_path)
    print("Saved predictions:", prediction_path)
    print("\nRandom Forest pipeline completed!")


if __name__ == "__main__":
    main()
