
from pathlib import Path
import time
import joblib
import numpy as np
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cylinder_wake_train_test.npz"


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
    print("AEROTWIN - XGBOOST TRAINING")
    print("---------------------------")

    X_train, X_test, y_train, y_test = load_prepared_data()

    print("Training data:", X_train.shape)
    print("Testing data:", X_test.shape)

    model = XGBRegressor(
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

    print("\nTraining XGBoost model...")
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

    model_path = model_dir / "xgboost_baseline.json"
    prediction_path = results_dir / "xgboost_predictions.npz"

    model.save_model(str(model_path))

    np.savez_compressed(
        prediction_path,
        y_true=y_test,
        y_pred=y_pred
    )

    print("\nSaved model:", model_path)
    print("Saved predictions:", prediction_path)
    print("\nXGBoost pipeline completed!")


if __name__ == "__main__":
    main()
