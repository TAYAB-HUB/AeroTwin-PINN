import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load training history
history = pd.read_csv(
    "aerotwin_outputs/training_history.csv"
)

# Create output directory
output_dir = Path("results/plots")
output_dir.mkdir(parents=True, exist_ok=True)

# Plot training losses
plt.figure(figsize=(10, 6))

plt.plot(
    history["epoch"],
    history["train_total"],
    label="Total Training Loss"
)

plt.plot(
    history["epoch"],
    history["train_data"],
    label="Data Loss"
)

plt.plot(
    history["epoch"],
    history["train_physics"],
    label="Physics Loss"
)

plt.plot(
    history["epoch"],
    history["val_mse"],
    label="Validation MSE"
)

plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Loss (log scale)")
plt.title("AeroTwin PINN Loss Convergence")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    output_dir / "loss_convergence.png",
    dpi=300
)

plt.show()

print("Loss convergence graph saved successfully!")