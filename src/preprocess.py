
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score



# 1. PROJECT PATHS


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cylinder_wake_ml_dataset.csv.gz"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cylinder_wake_train_test.npz"
)

MODEL_DIR = PROJECT_ROOT / "model"
SCALER_PATH = MODEL_DIR / "feature_scaler.pkl"



# 2. LOAD DATASET


print("\nAEROTWIN - DATA PREPROCESSING")
print("--------------------------------")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)



# 3. VALIDATE DATA


required_columns = ["x", "y", "t", "u", "v", "p"]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df = df[required_columns].copy()

if df.isnull().values.any():
    raise ValueError("Dataset contains missing values.")

if not np.isfinite(df.to_numpy()).all():
    raise ValueError("Dataset contains infinite values.")

print("Data validation successful!")
print("Missing values: 0")
print("Infinite values: 0")



# 4. CHRONOLOGICAL TRAIN-TEST SPLIT


# Use the earliest 80% of time steps for training.
# Use the latest 20% for testing.

unique_times = np.sort(df["t"].unique())

split_index = int(len(unique_times) * 0.80)
split_time = unique_times[split_index]

train_mask = df["t"] < split_time
test_mask = df["t"] >= split_time

X = df[["x", "y", "t"]]
y = df[["u", "v", "p"]]

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

if len(X_train) == 0 or len(X_test) == 0:
    raise ValueError("Training or testing data is empty.")

print("\nTrain-test split completed!")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Training time range:",
      X_train["t"].min(), "to", X_train["t"].max())
print("Testing time range:",
      X_test["t"].min(), "to", X_test["t"].max())



# 5. OUTLIER DETECTION


# IQR identifies unusually high or low values.
# We report these values but do not remove them,
# because extreme values may be physically meaningful.

print("\nOUTLIER DETECTION")
print("--------------------------------")

for column in required_columns:

    Q1 = df.loc[train_mask, column].quantile(0.25)
    Q3 = df.loc[train_mask, column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outlier_count = (
        (df.loc[train_mask, column] < lower_limit)
        | (df.loc[train_mask, column] > upper_limit)
    ).sum()

    print(f"{column}: {outlier_count} outlier candidates")

print("Outliers are reported, not removed.")



# 6. FEATURE SCALING


scaler = StandardScaler()

# Fit only on training data to prevent data leakage.
X_train_scaled = scaler.fit_transform(X_train)

# Apply the same scaler to testing data.
X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling completed!")
print("Training input shape:", X_train_scaled.shape)
print("Testing input shape:", X_test_scaled.shape)



# 7. SAVE PREPROCESSED DATA


OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    OUTPUT_PATH,
    X_train_scaled=X_train_scaled,
    X_test_scaled=X_test_scaled,
    y_train=y_train.to_numpy(),
    y_test=y_test.to_numpy(),
    X_train=X_train.to_numpy(),
    X_test=X_test.to_numpy()
)

print("\nPreprocessed data saved:")
print(OUTPUT_PATH)


# 8. SAVE FEATURE SCALER


MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(scaler, SCALER_PATH)

print("Feature scaler saved:")
print(SCALER_PATH)



# 9. DUMMY LINEAR REGRESSION TEST


# Use a sample for a quick preprocessing test.
# This does not replace your existing baseline model.

sample_size = min(50000, len(X_train_scaled))

X_sample = X_train_scaled[:sample_size]
y_sample = y_train.to_numpy()[:sample_size]

dummy_model = LinearRegression()

dummy_model.fit(X_sample, y_sample)

sample_predictions = dummy_model.predict(X_sample)

mse = mean_squared_error(y_sample, sample_predictions)
r2 = r2_score(y_sample, sample_predictions)

print("\nDUMMY LINEAR REGRESSION TEST")
print("--------------------------------")
print("Sample training rows:", sample_size)
print("MSE:", round(mse, 6))
print("R2 Score:", round(r2, 6))


# 10. COMPLETION


print("\n--------------------------------")
print("PREPROCESSING PIPELINE COMPLETED!")
print("--------------------------------")
