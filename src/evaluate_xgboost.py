
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREDICTION_PATH = PROJECT_ROOT / "results" / "xgboost_predictions.npz"
OUTPUT_PATH = PROJECT_ROOT / "results" / "xgboost_metrics.csv"

def main():
    print("AEROTWIN - XGBOOST EVALUATION")
    print("-----------------------------")

    with np.load(PREDICTION_PATH) as data:
        y_true = data["y_true"]
        y_pred = data["y_pred"]

    target_names = ["u", "v", "p"]
    results = []

    for i, target in enumerate(target_names):
        actual = y_true[:, i]
        predicted = y_pred[:, i]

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

        print(f"\nTarget: {target}")
        print(f"MAE:  {mae:.6f}")
        print(f"MSE:  {mse:.6f}")
        print(f"RMSE: {rmse:.6f}")
        print(f"R2:   {r2:.6f}")

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_PATH, index=False)

    print("\nMetrics saved to:", OUTPUT_PATH)
    print("\nXGBoost evaluation completed!")

if __name__ == "__main__":
    main()
