
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]

prediction_path = PROJECT_ROOT / "results" / "random_forest_predictions.npz"
plot_dir = PROJECT_ROOT / "results" / "plots"
plot_dir.mkdir(parents=True, exist_ok=True)

data = np.load(prediction_path)

actual = data["y_true"][:, 1]
predicted = data["y_pred"][:, 1]

# Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(actual, predicted, alpha=0.15, s=5)

minimum = min(actual.min(), predicted.min())
maximum = max(actual.max(), predicted.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "r--",
    label="Perfect prediction"
)

plt.xlabel("Actual V velocity")
plt.ylabel("Predicted V velocity")
plt.title("Random Forest: Actual vs Predicted V Velocity")
plt.legend()
plt.grid(True)
plt.tight_layout()

output_path = plot_dir / "random_forest_v_actual_vs_predicted.png"
plt.savefig(output_path, dpi=300)
plt.show()

print("Plot saved:", output_path)

