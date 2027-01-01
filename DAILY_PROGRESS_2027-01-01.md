# AeroTwin Daily Progress Update — 1 January 2027

## Work status

The chronological evaluation of the PINN and Baseline Neural Network has been completed using the Cylinder Wake dataset.

### Evaluation protocol
- Training observations: `t < 16` (800,000 observations)
- Test observations: `t >= 16` (200,000 observations)
- Inputs: `x`, `y`, `t`
- Outputs: `u`, `v`, `p`
- Both models were retrained from scratch.
- Normalization statistics were fitted on training data only.
- Prediction metrics were calculated on held-out future time steps.
- PDE residuals were calculated on the same 512 held-out test coordinates.

## Results recorded

### R² on the temporal test set

| Variable | PINN | Baseline NN |
|---|---:|---:|
| `u` | 0.664930 | 0.640743 |
| `v` | 0.434751 | 0.425570 |
| `p` | 0.506003 | 0.565730 |

### PDE residual MAE

| Equation | PINN | Baseline NN |
|---|---:|---:|
| Continuity | 0.051860 | 0.064121 |
| X-momentum | 0.072306 | 0.068695 |
| Y-momentum | 0.077294 | 0.075612 |

### Training duration

| Model | Seconds |
|---|---:|
| PINN | 455.18 |
| Baseline NN | 225.65 |

## Interpretation

The PINN achieved higher R² for both velocity outputs and a lower continuity residual. The Baseline NN achieved higher pressure R², lower momentum residuals, and shorter training time. Neither model is best across all evaluation criteria.

## Files produced by the evaluation run
- `final_comparison.csv`
- `pde_residual_comparison.csv`
- `training_times.csv`
- `run_metadata.json`

Notebook used: `AeroTwin_Temporal_Evaluation_PINN_vs_Baseline.ipynb`.

## Pending work
1. Re-evaluate Random Forest using the same chronological split before making a five-model ranking. Its previously reported result used a random split.
2. Verify `Re = 100` against authoritative dataset documentation.
3. Review the complete MSE, MAE, and RMSE columns alongside R² before final reporting.
4. Complete final dashboard and deployment checks.
5. Consolidate the final report and presentation using consistent evaluation protocols.

## Reproducibility note

Do not compare these temporal test metrics directly with earlier random-split scores. Keep each result labelled with its split protocol. Training times are specific to the runtime used and may vary across hardware.

---
**Project:** AeroTwin — Physics-Informed Neural Networks for Cylinder-Wake Flow  
**Update date:** 1 January 2027
