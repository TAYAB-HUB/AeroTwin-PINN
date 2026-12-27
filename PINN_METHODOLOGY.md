# AeroTwin -- PINN Methodology

## 1. Introduction

AeroTwin is a data-assisted Physics-Informed Neural Network (PINN)
project for modelling two-dimensional fluid flow around a cylinder using
CFD simulation data. The model predicts flow variables while
incorporating physical information from the incompressible
Navier--Stokes equations into its training objective. A conventional
supervised neural network is used as a baseline.

## 2. Dataset

The experiment uses `cylinder_nektar_wake.mat`, containing:

-   `X_star`: spatial coordinates, shape `(5000, 2)`.
-   `t`: 200 time values.
-   `U_star`: velocity data, shape `(5000, 2, 200)`.
-   `p_star`: pressure data, shape `(5000, 200)`.

Velocity components are extracted as `u = U_star[:, 0, :]` and
`v = U_star[:, 1, :]`. The observations are combined into 1,000,000
samples. Each input is `(x, y, t)` and each target is `(u, v, p)`.

The spatial ranges are approximately x = 1 to 8 and y = -2 to 2. Time
ranges from 0 to 19.9 in increments of 0.1.

## 3. Problem Formulation

The network learns the mapping:

`(x, y, t) → (u, v, p)`

where `u` is horizontal velocity, `v` is vertical velocity, and `p` is
pressure.

## 4. Governing Equations

The physics component is based on the two-dimensional incompressible
Navier--Stokes equations.

### 4.1 Continuity

`u_x + v_y = 0`

Residual:

`r_c = u_x + v_y`

### 4.2 X-momentum

`u_t + u u_x + v u_y + p_x - (1/Re)(u_xx + u_yy) = 0`

Residual:

`r_x = u_t + u u_x + v u_y + p_x - (1/Re)(u_xx + u_yy)`

### 4.3 Y-momentum

`v_t + u v_x + v v_y + p_y - (1/Re)(v_xx + v_yy) = 0`

Residual:

`r_y = v_t + u v_x + v v_y + p_y - (1/Re)(v_xx + v_yy)`

Subscripts denote partial derivatives. `Re = 100` is a working
assumption used in the current experiment; it has not been independently
verified as dataset metadata.

## 5. PINN Architecture

The model is implemented in PyTorch with:

-   Input dimension: 3 (`x`, `y`, `t`)
-   Output dimension: 3 (`u`, `v`, `p`)
-   Four hidden layers
-   64 neurons per hidden layer
-   `Tanh` activation
-   Input and output normalization

The network has approximately 12,739 trainable parameters.

## 6. Automatic Differentiation

PyTorch automatic differentiation calculates the derivatives needed by
the governing equations. First derivatives of velocity and pressure, and
second spatial derivatives of velocity, are used to calculate the
continuity and momentum residuals.

## 7. Training Method

The PINN uses observed CFD data and physics residuals.

### 7.1 Data loss

`L_data = mean((u_pred-u_true)^2 + (v_pred-v_true)^2 + (p_pred-p_true)^2)`

### 7.2 Physics loss

`L_physics = mean(r_c^2 + r_x^2 + r_y^2)`

### 7.3 Combined loss

`L_total = L_data + λ_physics L_physics`

The recorded physics weight is `λ_physics = 0.1`.

### 7.4 Training configuration

-   Optimizer: Adam
-   Learning rate: 0.001
-   Epochs: 20
-   Batch size: 1024
-   Physics batch size: 128
-   Random seed: 42
-   Device: CPU
-   Data split: 80% training and 20% validation, randomly split at
    observation level

## 8. Baseline Neural Network

A supervised baseline neural network is used for comparison. It has
three input features, four hidden layers with 64 neurons each, `Tanh`
activation, and three output features. Unlike the PINN, its training
objective uses supervised data loss without the physics-residual term.

Both models use the same validation observations for prediction metrics.
The recorded physics-residual comparison evaluates both models on the
same 512 validation points.

## 9. Evaluation Metrics

Prediction performance is measured using:

-   **MAE:** Mean Absolute Error.
-   **RMSE:** Root Mean Squared Error.
-   **R²:** Coefficient of Determination.

Physics consistency is assessed using mean absolute and root-mean-square
residuals for continuity, X-momentum, and Y-momentum.

## 10. Recorded Validation Results

### 10.1 Prediction metrics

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
velocity. The results do not show that the PINN is more accurate on
every variable.

### 10.2 Physics residual comparison

Both models were evaluated on the same 512 validation points.

  Equation       PINN MAE   Baseline MAE   PINN RMS   Baseline RMS
  ------------ ---------- -------------- ---------- --------------
  Continuity     0.019848       0.025882   0.028153       0.035905
  X-momentum     0.011965       0.013931   0.017999       0.023193
  Y-momentum     0.013622       0.014077   0.020349       0.022292

On this shared sample, the PINN has lower reported residuals for all
three equations. This comparison is limited to the 512 sampled
validation points.

## 11. Streamlit Dashboard

The dashboard presents validation metrics, PINN and baseline prediction
comparisons, interactive predictions from spatial and temporal inputs,
physics-residual comparisons, and dataset information. It loads saved
model checkpoints and evaluation files from the project output
directory.

## 12. Limitations

-   This is a data-assisted PINN because supervised CFD observations are
    used during training.
-   `Re = 100` is a working assumption, not verified dataset metadata.
-   The random observation-level split does not establish generalisation
    to unseen time steps.
-   The physics-residual comparison uses 512 shared validation points.
-   The available dataset description does not establish that
    cylinder-wall boundary points or explicit boundary-condition samples
    are included in training.
-   Results apply to the current dataset, split, model configuration,
    and training run.

## 13. Conclusion

AeroTwin combines supervised CFD observations with Navier--Stokes
residual regularization to train a data-assisted PINN for predicting
two-dimensional cylinder-wake flow variables. In the recorded
experiment, the baseline has slightly better overall prediction
accuracy, while the PINN has lower physics residuals on the shared
512-point comparison. This illustrates the distinction between matching
observed data and satisfying governing physical equations.

## 14. Reference

Raissi, M., Perdikaris, P., and Karniadakis, G. E. (2019).
"Physics-informed neural networks: A deep learning framework for solving
forward and inverse problems involving nonlinear partial differential
equations." *Journal of Computational Physics*, 378, 686--707.

https://doi.org/10.1016/j.jcp.2018.10.045
