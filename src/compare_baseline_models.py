
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

# Load evaluation metrics
linear_path = RESULTS_DIR / "baseline_metrics.csv"
forest_path = RESULTS_DIR / "random_forest_metrics.csv"
xgboost_path = RESULTS_DIR / "xgboost_metrics.csv"

linear = pd.read_csv(linear_path)
forest = pd.read_csv(forest_path)
xgboost = pd.read_csv(xgboost_path)

# Add model names
linear["Model"] = "Linear Regression"
forest["Model"] = "Random Forest"
xgboost["Model"] = "XGBoost"

# Combine all three models
comparison = pd.concat(
    [linear, forest, xgboost],
    ignore_index=True
)

# Arrange columns
comparison = comparison[
    ["Model", "Target", "MAE", "MSE", "RMSE", "R2"]
]

# Save comparison
output_path = RESULTS_DIR / "baseline_model_comparison.csv"
comparison.to_csv(output_path, index=False)

print("\nAEROTWIN - BASELINE MODEL COMPARISON")
print("------------------------------------")
print(comparison.to_string(index=False))

print("\nComparison saved:", output_path)
