# AeroTwin Temporal Evaluation — 31 December 2026

## Objective
Retrain and evaluate the PINN and data-only Baseline Neural Network using a chronological split, testing on time steps not seen during training.

## Evaluation protocol

| Setting | Value |
|---|---|
| Training split | `t < 16` |
| Test split | `t >= 16` |
| Training observations | 800,000 |
| Test observations | 200,000 |
| Inputs | `x`, `y`, `t` |
| Outputs | `u`, `v`, `p` |
| Epochs | 20 |
| Batch size | 1,024 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| PINN physics-loss weight | 0.1 |
| PDE residual sample | 512 shared held-out test coordinates |
| Reynolds number used | 100 (assumption; verification remains a follow-up) |

Both models were retrained from scratch. Normalization statistics were fitted on training data only and applied to the test data. The test set was not used for model selection.

## Test-set prediction results

### R²

| Variable | PINN | Baseline NN |
|---|---:|---:|
| Horizontal velocity (`u`) | 0.664930 | 0.640743 |
| Vertical velocity (`v`) | 0.434751 | 0.425570 |
| Pressure (`p`) | 0.506003 | 0.565730 |

PINN achieved higher R² for both velocity components. Baseline NN achieved higher R² for pressure.

## Physics residuals

Mean absolute residuals on the same 512 held-out test coordinates:

| Equation | PINN MAE | Baseline NN MAE |
|---|---:|---:|
| Continuity | 0.051860 | 0.064121 |
| X-momentum | 0.072306 | 0.068695 |
| Y-momentum | 0.077294 | 0.075612 |

PINN had the lower continuity residual. Baseline NN had lower X- and Y-momentum residuals.

## Training time

| Model | Seconds | Minutes |
|---|---:|---:|
| PINN | 455.18 | 7.59 |
| Baseline NN | 225.65 | 3.76 |

Training time covers the model training loop, not data preparation or evaluation.

## Interpretation

The temporal test is more demanding than the earlier observation-level random split because the models must predict later time steps. Neither model dominates every metric:

- PINN performs better on velocity R² and continuity residual.
- Baseline NN performs better on pressure R², both momentum residuals, and training time.
- The results show a trade-off between predictive performance, equation residuals, and computational cost.

## Limitations and next steps

1. Evaluate Random Forest on the same chronological split before producing a fully comparable five-model ranking. Its earlier reported score used a random split and must not be directly ranked against these temporal results.
2. Verify the Reynolds-number value against authoritative dataset metadata/documentation.
3. Repeat evaluation with additional random seeds and consider sensitivity to the physics-loss weight.
4. Complete final dashboard/deployment checks and consolidate the project report.

## Generated result files

The Colab run generated:

- `final_comparison.csv` — per-variable MSE, MAE, RMSE, R², and training time.
- `pde_residual_comparison.csv` — PDE residual MAE and RMSE for both models.
- `training_times.csv` — measured training durations.
- `run_metadata.json` — split, configuration, device, and run metadata.

Commit these result files alongside this report if they are part of the team's agreed repository structure. Preserve earlier results with their original split/protocol labels rather than overwriting them.
