# AeroTwin -- Experiment Log

## 1. Purpose

This document records the configuration and results of the current
AeroTwin cylinder-wake experiment for reproducibility and project
handover.

## 2. Dataset

-   Dataset file: `cylinder_nektar_wake.mat`
-   Spatial coordinates: 5,000 points with two coordinate values per
    point.
-   Time values: 200.
-   Velocity array: `U_star` with shape `(5000, 2, 200)`.
-   Pressure array: `p_star` with shape `(5000, 200)`.
-   Combined observations: 1,000,000.
-   Inputs: `(x, y, t)`.
-   Outputs: `(u, v, p)`.

## 3. Model Configuration

### PINN

  Setting                    Value
  -------------------------- --------------------------
  Framework                  PyTorch
  Input features             3
  Output features            3
  Hidden layers              4
  Neurons per hidden layer   64
  Activation                 Tanh
  Optimizer                  Adam
  Learning rate              0.001
  Epochs                     20
  Data batch size            1024
  Physics batch size         128
  Physics loss weight        0.1
  Random seed                42
  Device                     CPU
  Reynolds number            100 (working assumption)

### Baseline neural network

The baseline uses three input features, four hidden layers with 64
neurons each, Tanh activation and three output features. It is trained
with supervised data loss, without the PINN physics-residual term.

## 4. Data Split and Evaluation

The observations were randomly split into 80% training and 20%
validation data. This is an observation-level split and does not
establish generalisation to unseen time steps.

Prediction metrics: - Mean Absolute Error (MAE) - Root Mean Squared
Error (RMSE) - R² score

Physics residuals: - Continuity - X-momentum - Y-momentum

The recorded physics comparison uses the same 512 validation points for
both models.

## 5. Prediction Results

  ------------------------------------------------------------------------------
  Variable       PINN MAE  PINN RMSE    PINN R²   Baseline   Baseline   Baseline
                                                       MAE       RMSE         R²
  ------------ ---------- ---------- ---------- ---------- ---------- ----------
  Horizontal     0.007864   0.011035   0.998496   0.007668   0.010298   0.998691
  velocity (u)                                                        

  Vertical       0.007692   0.010851   0.998430   0.008004   0.010837   0.998435
  velocity (v)                                                        

  Pressure (p)   0.002431   0.003425   0.998892   0.002332   0.003232   0.999013
  ------------------------------------------------------------------------------

The baseline has slightly lower overall prediction errors for horizontal
velocity and pressure. The PINN has a slightly lower MAE for vertical
velocity. These results do not show that either model is better on every
metric.

## 6. Physics Residual Results

Both models were evaluated on the same 512 validation points.

  Equation       PINN MAE   Baseline MAE   PINN RMS   Baseline RMS
  ------------ ---------- -------------- ---------- --------------
  Continuity     0.019848       0.025882   0.028153       0.035905
  X-momentum     0.011965       0.013931   0.017999       0.023193
  Y-momentum     0.013622       0.014077   0.020349       0.022292

On this sampled comparison, the PINN has lower reported residuals for
all three equations. The result is limited to the selected 512 points.

## 7. Output Files

The recorded experiment outputs are stored in `aerotwin_outputs/`:

-   `aerotwin_pinn_checkpoint.pt`
-   `baseline_nn_checkpoint.pt`
-   `model_comparison.csv`
-   `physics_comparison.csv`
-   `physics_residuals.csv`
-   `run_metadata.json`
-   `training_history.csv`
-   `validation_metrics.csv`

Use these files as the source of saved checkpoints and tabulated
evaluation results. If a new experiment is run, update this log only
after checking its output files.

## 8. Interpretation

The experiment evaluates prediction accuracy against held-out
observations separately from physics consistency measured using PDE
residuals.

The baseline achieved slightly better overall prediction metrics in the
recorded comparison, while the PINN had lower continuity and momentum
residuals on the shared 512-point sample. This reflects the different
training objectives: supervised data fitting for the baseline and data
fitting plus physics regularization for the PINN.

## 9. Limitations and Reproducibility Notes

-   The PINN is data-assisted because it uses supervised CFD
    observations during training.
-   Reynolds number `Re = 100` is a working assumption and is not
    independently verified here as dataset metadata.
-   The random observation-level validation split does not demonstrate
    generalisation to unseen time steps.
-   The physics-residual comparison covers 512 shared validation points,
    not the full validation set.
-   Results depend on the dataset, preprocessing, split, model
    configuration and training run recorded above.

## 10. Reference

Raissi, M., Perdikaris, P., and Karniadakis, G. E. (2019).
"Physics-informed neural networks: A deep learning framework for solving
forward and inverse problems involving nonlinear partial differential
equations." *Journal of Computational Physics*, 378, 686--707.

https://doi.org/10.1016/j.jcp.2018.10.045
