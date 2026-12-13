
from pathlib import Path
from scipy.io import loadmat
import numpy as np

# Locate the dataset
file_path = Path("cylinder_nektar_wake.mat")

# Check whether the file exists
if not file_path.exists():
    print("Dataset file not found!")
else:
    print("Dataset found successfully!")

    # Load MATLAB dataset
    data = loadmat(file_path)

    print("\nDATASET STRUCTURE")
    print("-------------------------")

    # Display available variables
    for key, value in data.items():

        # Ignore MATLAB internal variables
        if key.startswith("__"):
            continue

        print(f"\nVariable name: {key}")

        if isinstance(value, np.ndarray):
            print("Shape:", value.shape)
            print("Data type:", value.dtype)
        else:
            print("Data type:", type(value))

    print("\nDataset inspection completed!")
