
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_ROOT / "results" / "data_efficiency_results.csv"
OUTPUT_PATH = PROJECT_ROOT / "results" / "final_comparison.csv"

# Load the completed data-efficiency experiment.
df = pd.read_csv(INPUT_PATH)

# Use only the experiments with 100% training data.
full_data = df[df["Training_Percentage"] == 100].copy()

if full_data.empty:
    raise ValueError("No 100% training-data results found.")

# Calculate average metrics across u, v and p.
summary = (
    full_data.groupby("Model", as_index=False)
    .agg(
        MSE=("MSE", "mean"),
        R2=("R2", "mean"),
        Data_Needed=("Training_Samples", "max"),
        Time=("Training_Time_Seconds", "first")
    )
)

# Build the required comparison structure.
final_df = pd.DataFrame({
    "Model": summary["Model"],
    "MSE": summary["MSE"],
    "R2": summary["R2"],
    "Data Needed": summary["Data_Needed"],
    "PDE Residual": "N/A",
    "Time": summary["Time"].round(2)
})

# Save results.
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
final_df.to_csv(OUTPUT_PATH, index=False)

print("\nAEROTWIN FINAL MODEL COMPARISON")
print("--------------------------------")
print(final_df.to_string(index=False))

print("\nSaved successfully:", OUTPUT_PATH)
print("\nNote: MSE and R2 are averages across u, v and p.")
print("PDE residual is N/A for data-only baseline models.")
