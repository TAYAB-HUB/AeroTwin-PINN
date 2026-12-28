# AeroTwin – Week 4 Dashboard and Review Update

**Contributor:** Yogesh Reddy  
**Project:** AeroTwin – Physics-Informed Neural Networks for Cylinder-Wake Flow  
**Date:** 29 December 2026

## 1. Streamlit dashboard

Live dashboard: https://aerotwin-pinn.streamlit.app/

The dashboard brings together:
- Model performance metrics (MAE, RMSE and R-squared).
- Prediction accuracy comparison between the PINN and baseline neural network.
- Interactive predictions using x-coordinate, y-coordinate and time as inputs.
- Physics-residual comparison for the continuity, X-momentum and Y-momentum equations.
- Dataset information.

## 2. Recorded model evaluation findings

PINN validation metrics:

| Output | MAE | R-squared |
|---|---:|---:|
| Horizontal velocity (u) | 0.007864 | 0.998496 |
| Vertical velocity (v) | 0.007692 | 0.998430 |
| Pressure (p) | 0.002431 | 0.998892 |

The baseline neural network achieved slightly better overall prediction accuracy in the recorded comparison. The PINN produced lower physics-residual MAE values on the same 512 evaluation points:

| Equation | PINN MAE | Baseline MAE |
|---|---:|---:|
| Continuity | 0.019848 | 0.025882 |
| X-momentum | 0.011965 | 0.013931 |
| Y-momentum | 0.013622 | 0.014077 |

These results indicate better physics consistency for the PINN on the evaluated sample. They do not establish better prediction accuracy or generalization under every condition.

## 3. Training configuration

- Framework: PyTorch
- Optimizer: Adam
- Learning rate: 0.001
- Training duration: 20 epochs
- Network: 4 hidden layers, 64 neurons per layer
- Activation: Tanh

## 4. Review preparation

Prepared explanations and a demonstration flow covering:
- Dataset inputs (x, y, time) and outputs (u, v, pressure).
- PINN architecture and automatic differentiation.
- Data loss and physics loss.
- Baseline comparison and physics-residual results.
- Streamlit dashboard features and interactive predictions.

## 5. Remaining work and limitations

- Test the model on unseen time steps to assess temporal generalization.
- Verify the Reynolds-number assumption against the dataset provenance.
- Continue testing dashboard behaviour and model predictions.
- Complete final integration and documentation with the project team.

**Note:** This file records the current implementation and evaluation findings. It does not claim that the remaining validation and integration tasks are complete.
