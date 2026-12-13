
import numpy as np
from scipy.io import loadmat

# Load the Cylinder Wake dataset
data = loadmat("cylinder_nektar_wake.mat")

# Extract the important variables
X_star = data["X_star"]
t = data["t"]
U_star = data["U_star"]
p_star = data["p_star"]

print("=" * 50)
print("CYLINDER WAKE DATASET VALIDATION")
print("=" * 50)

# 1. Check dataset dimensions
print("\n1. DATASET DIMENSIONS")

print("X_star:", X_star.shape)
print("t:", t.shape)
print("U_star:", U_star.shape)
print("p_star:", p_star.shape)

# 2. Check missing values and infinite values
print("\n2. MISSING AND INFINITE VALUES")

variables = {
    "X_star": X_star,
    "t": t,
    "U_star": U_star,
    "p_star": p_star
}

for name, array in variables.items():
    nan_count = np.isnan(array).sum()
    inf_count = np.isinf(array).sum()

    print(f"\n{name}")
    print("NaN values:", nan_count)
    print("Infinite values:", inf_count)

# 3. Check minimum and maximum values
print("\n3. VALUE RANGES")

for name, array in variables.items():
    print(f"\n{name}")
    print("Minimum:", np.min(array))
    print("Maximum:", np.max(array))

# 4. Check duplicate spatial coordinates
print("\n4. DUPLICATE SPATIAL COORDINATES")

unique_coordinates = np.unique(X_star, axis=0)

total_coordinates = len(X_star)
unique_count = len(unique_coordinates)
duplicate_count = total_coordinates - unique_count

print("Total coordinates:", total_coordinates)
print("Unique coordinates:", unique_count)
print("Duplicate coordinates:", duplicate_count)

# 5. Check time values
print("\n5. TIME VALIDATION")

unique_times = np.unique(t)

print("Total time values:", len(t))
print("Unique time values:", len(unique_times))
print("Duplicate time values:", len(t) - len(unique_times))

# 6. Separate velocity components
print("\n6. VELOCITY AND PRESSURE CHECK")

u = U_star[:, 0, :]
v = U_star[:, 1, :]

print("Velocity u shape:", u.shape)
print("Velocity v shape:", v.shape)
print("Pressure p shape:", p_star.shape)

print("\nVelocity u range:", np.min(u), "to", np.max(u))
print("Velocity v range:", np.min(v), "to", np.max(v))
print("Pressure range:", np.min(p_star), "to", np.max(p_star))

# 7. Final validation summary
print("\n7. VALIDATION SUMMARY")

all_finite = all(
    np.isfinite(array).all()
    for array in variables.values()
)

expected_shapes = (
    X_star.shape == (5000, 2)
    and t.shape == (200, 1)
    and U_star.shape == (5000, 2, 200)
    and p_star.shape == (5000, 200)
)

print("All values are finite:", all_finite)
print("Expected dimensions matched:", expected_shapes)

if all_finite and expected_shapes:
    print("\nBasic dataset validation PASSED.")
else:
    print("\nDataset validation needs further investigation.")

print("\nDataset validation completed!")
