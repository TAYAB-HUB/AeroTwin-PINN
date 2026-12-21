
import streamlit as st
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

st.set_page_config(
    page_title="AeroTwin | PINN Dashboard",
    page_icon="🌊",
    layout="wide"
)

OUTPUT_DIR = "aerotwin_outputs"
DEVICE = torch.device("cpu")

# Model architecture
class AeroTwinModel(nn.Module):
    def __init__(self, input_dim=3, output_dim=3, width=64, hidden_layers=4):
        super().__init__()

        self.register_buffer("x_mean", torch.zeros(input_dim))
        self.register_buffer("x_std", torch.ones(input_dim))
        self.register_buffer("y_mean", torch.zeros(output_dim))
        self.register_buffer("y_std", torch.ones(output_dim))

        layers = [
            nn.Linear(input_dim, width),
            nn.Tanh()
        ]

        for _ in range(hidden_layers - 1):
            layers.extend([
                nn.Linear(width, width),
                nn.Tanh()
            ])

        layers.append(nn.Linear(width, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


@st.cache_resource
def load_models():
    pinn_path = os.path.join(
        OUTPUT_DIR, "aerotwin_pinn_checkpoint.pt"
    )
    baseline_path = os.path.join(
        OUTPUT_DIR, "baseline_nn_checkpoint.pt"
    )

    if not os.path.exists(pinn_path):
        raise FileNotFoundError(pinn_path)

    if not os.path.exists(baseline_path):
        raise FileNotFoundError(baseline_path)

    checkpoint = torch.load(
        pinn_path, map_location=DEVICE, weights_only=False
    )

    architecture = checkpoint["architecture"]

    pinn_model = AeroTwinModel(**architecture)
    pinn_model.load_state_dict(checkpoint["model_state_dict"])
    pinn_model.eval()

    baseline_model = AeroTwinModel(**architecture)
    baseline_state = torch.load(
        baseline_path, map_location=DEVICE, weights_only=True
    )
    baseline_model.load_state_dict(baseline_state, strict=False)
    baseline_model.eval()

    normalization = checkpoint["normalization"]

    return (
        pinn_model,
        baseline_model,
        normalization
    )


st.title("🌊 AeroTwin")
st.subheader("Physics-Informed Neural Network for 2D Cylinder-Wake Flow")
st.caption("CFD-assisted flow prediction | PINN vs Baseline Neural Network")

try:
    pinn_model, baseline_model, norm = load_models()
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# Load comparison data
comparison_path = os.path.join(
    OUTPUT_DIR, "model_comparison.csv"
)
physics_path = os.path.join(
    OUTPUT_DIR, "physics_comparison.csv"
)

if not os.path.exists(comparison_path) or not os.path.exists(physics_path):
    st.error("Comparison CSV files are missing.")
    st.stop()

comparison = pd.read_csv(comparison_path)
physics = pd.read_csv(physics_path)


# Model performance
st.header("1. Model Performance")

col1, col2, col3 = st.columns(3)

for col, variable in zip(
    [col1, col2, col3],
    ["U velocity", "V velocity", "Pressure"]
):
    row = comparison[
        comparison["Variable"] == variable
    ].iloc[0]

    col.metric(
        variable,
        f"PINN MAE: {row['PINN_MAE']:.5f}",
        delta=f"{row['Baseline_MAE'] - row['PINN_MAE']:.5f} vs baseline"
    )


st.header("2. Prediction Accuracy Comparison")

metric_choice = st.selectbox(
    "Select evaluation metric",
    ["MAE", "RMSE", "R2"]
)

fig, ax = plt.subplots(figsize=(9, 4))

x = np.arange(len(comparison))
width = 0.35

ax.bar(
    x - width / 2,
    comparison[f"Baseline_{metric_choice}"],
    width,
    label="Baseline NN"
)

ax.bar(
    x + width / 2,
    comparison[f"PINN_{metric_choice}"],
    width,
    label="PINN"
)

ax.set_xticks(x)
ax.set_xticklabels(comparison["Variable"])
ax.set_ylabel(metric_choice)
ax.set_title(f"{metric_choice} Comparison")
ax.legend()

st.pyplot(fig)
plt.close(fig)


# Interactive prediction
st.header("3. Interactive Flow Prediction")

model_choice = st.selectbox(
    "Choose prediction model",
    ["PINN", "Baseline Neural Network"]
)

c1, c2, c3 = st.columns(3)

with c1:
    x_value = st.slider(
        "X coordinate",
        min_value=1.0,
        max_value=8.0,
        value=4.5,
        step=0.1
    )

with c2:
    y_value = st.slider(
        "Y coordinate",
        min_value=-2.0,
        max_value=2.0,
        value=0.0,
        step=0.1
    )

with c3:
    t_value = st.slider(
        "Time",
        min_value=0.0,
        max_value=19.9,
        value=10.0,
        step=0.1
    )


if st.button("Predict Flow", type="primary"):

    X_mean = np.asarray(
        norm["X_mean"], dtype=np.float32
    )
    X_std = np.asarray(
        norm["X_std"], dtype=np.float32
    )
    Y_mean = np.asarray(
        norm["Y_mean"], dtype=np.float32
    )
    Y_std = np.asarray(
        norm["Y_std"], dtype=np.float32
    )

    input_data = np.array(
        [[x_value, y_value, t_value]],
        dtype=np.float32
    )

    normalized_input = (input_data - X_mean) / X_std

    input_tensor = torch.tensor(
        normalized_input, dtype=torch.float32
    )

    selected_model = (
        pinn_model
        if model_choice == "PINN"
        else baseline_model
    )

    with torch.no_grad():
        prediction = selected_model(input_tensor).numpy()

    prediction = prediction * Y_std + Y_mean

    u_pred, v_pred, p_pred = prediction[0]

    col1, col2, col3 = st.columns(3)

    col1.metric("U Velocity", f"{u_pred:.6f}")
    col2.metric("V Velocity", f"{v_pred:.6f}")
    col3.metric("Pressure", f"{p_pred:.6f}")

    st.success(
        f"Prediction generated using {model_choice}."
    )



# Physics residuals
st.header("4. Navier–Stokes Physics Residuals")

st.caption(
    "PINN and Baseline NN evaluated on the same 512 validation "
    "points using physical coordinates and outputs (Re = 100)."
)

residual_metric = st.selectbox(
    "Select residual metric",
    ["MAE", "RMS"]
)

baseline_column = f"Baseline_{residual_metric}"
pinn_column = f"PINN_{residual_metric}"

fig, ax = plt.subplots(figsize=(9, 4))

x = np.arange(len(physics))
width = 0.35

ax.bar(
    x - width / 2,
    physics[baseline_column],
    width,
    label="Baseline NN"
)

ax.bar(
    x + width / 2,
    physics[pinn_column],
    width,
    label="PINN"
)

ax.set_xticks(x)
ax.set_xticklabels(physics["Equation"])
ax.set_ylabel(f"{residual_metric} Residual")
ax.set_title(f"Physics Residual Comparison ({residual_metric})")
ax.legend()

st.pyplot(fig)
plt.close(fig)

st.subheader("Residual Comparison Results")
st.dataframe(physics, use_container_width=True)

st.success(
    "The PINN achieved lower MAE and RMS residuals for all "
    "three governing equations on the shared validation sample."
)

st.caption(
    "Evaluation used 512 shared validation points. "
    "Reynolds number = 100 (working benchmark assumption)."
)



# Dataset information
st.header("5. Dataset Information")

c1, c2, c3 = st.columns(3)

c1.metric("Spatial Points", "5,000")
c2.metric("Time Steps", "200")
c3.metric("Total Observations", "1,000,000")

st.write("""
**Methodology**

- CFD dataset: Cylinder wake flow.
- Neural network: 4 hidden layers, 64 neurons per layer.
- PINN: Supervised data loss combined with Navier–Stokes residual loss.
- Baseline: Supervised neural network without physics loss.
- Reynolds number: 100 (working benchmark assumption).
""")

st.info(
    "The Baseline Neural Network achieved slightly better overall "
    "prediction accuracy, while the PINN achieved lower "
    "Navier–Stokes residuals on the shared 512-point evaluation. "
    "These results illustrate the trade-off between data-fitting "
    "accuracy and physical consistency."
)


st.caption(
    "AeroTwin | Physics-Informed Machine Learning Project"
)
