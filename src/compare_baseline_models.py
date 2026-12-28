
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

linear_path = RESULTS_DIR / "baseline_metrics.csv"
forest_path = RESULTS_DIR / "random_forest_metrics.csv"

linear = pd.read_csv(linear_path)
forest = pd.read_csv(forest_path)

linear["Model"] = "Linear Regression"
forest["Model"] = "Random Forest"

comparison = pd.concat(
    [linear, forest],
    ignore_index=True
)

comparison = comparison[
    ["Model", "Target", "MAE", "MSE", "RMSE", "R2"]
]

output_path = RESULTS_DIR / "baseline_model_comparison.csv"

comparison.to_csv(output_path, index=False)

print("\nAEROTWIN - BASELINE MODEL COMPARISON")
print("------------------------------------")
print(comparison.to_string(index=False))

print("\nComparison saved:", output_path)
