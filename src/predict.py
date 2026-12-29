
"""
AeroTwin - Prediction API
Member 3: Baseline ML and Backend

Inputs: x, y, t
Outputs: u, v, p

Note: Reynolds number is fixed at Re = 100
for the current Cylinder Wake dataset.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor


# --------------------------------------------------
# 1. Project paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "model"

SCALER_PATH = MODEL_DIR / "feature_scaler.pkl"

REYNOLDS_NUMBER_ASSUMPTION = 100

MODEL_PATHS = {
    "linear_regression": (
        MODEL_DIR / "linear_regression_baseline.pkl"
    ),
    "random_forest": (
        MODEL_DIR / "random_forest_baseline.pkl"
    ),
    "xgboost": (
        MODEL_DIR / "xgboost_baseline.json"
    )
}


# --------------------------------------------------
# 2. Prediction API class
# --------------------------------------------------

class AeroTwinPredictor:

    def __init__(self):

        if not SCALER_PATH.exists():
            raise FileNotFoundError(
                f"Scaler not found: {SCALER_PATH}"
            )

        self.scaler = joblib.load(SCALER_PATH)

        if self.scaler.n_features_in_ != 3:
            raise ValueError(
                "Expected scaler with 3 input features: x, y, t."
            )

        # Load models only when they are requested.
        self.models = {}

        print("AeroTwin Prediction API initialized.")


    # --------------------------------------------------
    # 3. Load selected trained model
    # --------------------------------------------------

    def load_model(self, model_name):

        if model_name not in MODEL_PATHS:
            raise ValueError(
                f"Unknown model: {model_name}. "
                f"Choose from {list(MODEL_PATHS.keys())}"
            )

        if model_name in self.models:
            return self.models[model_name]

        model_path = MODEL_PATHS[model_name]

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        if model_name == "xgboost":

            model = XGBRegressor()
            model.load_model(str(model_path))

        else:

            model = joblib.load(model_path)

        self.models[model_name] = model

        print(f"Loaded model: {model_name}")

        return model


    # --------------------------------------------------
    # 4. Predict flow variables
    # --------------------------------------------------

    def predict(self, x, y, t, model_name="xgboost"):

        # Validate numerical inputs.
        try:
            input_data = np.asarray(
                [[x, y, t]],
                dtype=float
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                "x, y and t must be numerical values."
            ) from error

        if not np.isfinite(input_data).all():
            raise ValueError(
                "Input values cannot contain NaN or infinity."
            )

        # Scale inputs using the original training scaler.
        input_df = pd.DataFrame(
            input_data,
            columns=["x", "y", "t"]
        )

        scaled_input = self.scaler.transform(input_df)

        # Load and use the requested model.
        selected_model = self.load_model(model_name)

        prediction = np.asarray(
            selected_model.predict(scaled_input)
        ).reshape(-1)

        if prediction.size != 3:
            raise ValueError(
                "Expected exactly three outputs: u, v and p."
            )

        # Return structured prediction results.
        result = {
            "model": model_name,

            "input": {
                "x": float(x),
                "y": float(y),
                "t": float(t)
            },

            "reynolds_number_assumption": (
                REYNOLDS_NUMBER_ASSUMPTION
            ),

            "prediction": {
                "u": float(prediction[0]),
                "v": float(prediction[1]),
                "p": float(prediction[2])
            }
        }

        return result


# --------------------------------------------------
# 5. Test prediction API
# --------------------------------------------------

if __name__ == "__main__":

    predictor = AeroTwinPredictor()

    result = predictor.predict(
        x=1.0,
        y=0.0,
        t=10.0,
        model_name="xgboost"
    )

    print("\nAEROTWIN PREDICTION RESULT")
    print("--------------------------")

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nPrediction API test completed!")
