# AeroTwin -- Deployment Guide

## 1. Project Overview

AeroTwin is a Physics-Informed Neural Network (PINN) project focused on
modelling two-dimensional fluid flow around a cylinder.

The current implementation is a **data-assisted PINN**: it uses CFD
observations together with physics-based regularization derived from the
incompressible Navier--Stokes equations.

The Streamlit dashboard allows users to inspect model performance,
compare PINN and baseline predictions, explore interactive predictions,
and review physics residuals.

## 2. Technology Stack

-   Python -- core programming language
-   PyTorch -- neural network implementation and inference
-   Streamlit -- interactive dashboard
-   NumPy and Pandas -- numerical computing and data handling
-   Matplotlib and Plotly -- visualisation
-   SciPy -- scientific computing and MATLAB dataset support
-   scikit-learn -- preprocessing and evaluation utilities

See `requirements.txt` for the repository's dependency list.

## 3. Repository Files

The dashboard and its supporting outputs are organised as follows:

``` text
AeroTwin-PINN/
├── app.py
├── requirements.txt
├── README.md
├── DEPLOYMENT.md
├── aerotwin_outputs/
│   ├── aerotwin_pinn_checkpoint.pt
│   ├── baseline_nn_checkpoint.pt
│   ├── model_comparison.csv
│   ├── physics_comparison.csv
│   ├── physics_residuals.csv
│   ├── run_metadata.json
│   ├── training_history.csv
│   └── validation_metrics.csv
├── cylinder_nektar_wake.mat
└── airfoil_self_noise.dat
```

The repository may contain additional notebooks and supporting files.
Check the actual branch contents if the structure changes.

## 4. Prerequisites

For a local run, install: - Python (use a version compatible with the
packages in `requirements.txt`) - pip - Git

You also need the model checkpoint and CSV files used by `app.py`.

## 5. Get the Project

Clone the repository:

``` bash
git clone https://github.com/TAYAB-HUB/AeroTwin-PINN.git
cd AeroTwin-PINN
```

If you are using a branch other than the repository's default branch,
check it out before running the app:

``` bash
git checkout yogesh-pinn
```

## 6. Install Dependencies

``` bash
pip install -r requirements.txt
```

## 7. Run the Streamlit Dashboard

From the project root, run:

``` bash
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

## 8. Model and Output Files

The dashboard uses these trained model checkpoints:

-   `aerotwin_outputs/aerotwin_pinn_checkpoint.pt` -- PINN checkpoint.
-   `aerotwin_outputs/baseline_nn_checkpoint.pt` -- baseline neural
    network checkpoint.

The `aerotwin_outputs/` directory also contains CSV files used for model
comparison, validation metrics, training history, and physics residual
analysis.

Keep the file paths in `app.py` consistent with the repository
structure. If a required file is missing, the dashboard may fail during
startup or model loading.

## 9. Dashboard Features

The current dashboard includes: 1. Model performance metrics for the
PINN and baseline models. 2. Prediction comparison visualisations. 3.
Interactive predictions using spatial and temporal inputs. 4. Continuity
and momentum physics-residual comparisons. 5. Dataset and experiment
information.

The dashboard's displayed outputs depend on the checkpoint and
evaluation files included in the selected branch.

## 10. Evaluation

The project reports prediction metrics including: - Mean Absolute Error
(MAE) - Root Mean Squared Error (RMSE) - Coefficient of Determination
(R²)

Physics consistency is assessed using residuals for: - Continuity
equation - X-momentum equation - Y-momentum equation

The recorded physics comparison evaluates both models on the same 512
validation points. Refer to the CSV outputs and README for the recorded
values and experiment details.

## 11. Streamlit Community Cloud Deployment

To deploy the dashboard using Streamlit Community Cloud:

1.  Sign in to Streamlit Community Cloud with an authorised GitHub
    account.
2.  Choose the AeroTwin repository.
3.  Select the branch containing the dashboard and supporting files.
4.  Set the application entry point to `app.py`.
5.  Ensure the deployment environment installs dependencies from
    `requirements.txt`.
6.  Deploy and inspect the application logs if startup fails.
7.  Test model loading, interactive predictions, and comparison charts
    using the hosted URL.

The GitHub account used for deployment must have the repository
permissions required by Streamlit. The repository and its contents
should only be made public with the project team's approval.

**Deployment status:** Update this section after the team confirms that
the hosted application is live and tested. Do not treat a local or
Colab/ngrok session as a permanent deployment.

## 12. Troubleshooting

### A model checkpoint cannot be found

-   Confirm that the checkpoint exists in `aerotwin_outputs/`.
-   Check that the path referenced in `app.py` matches the file's actual
    location.
-   Confirm that the checkpoint was committed to the selected branch.

### A Python package is missing

``` bash
pip install -r requirements.txt
```

If the issue continues, check the package name and Python compatibility
in the deployment logs.

### The Streamlit app does not start

-   Read the error shown in the Streamlit logs.
-   Check for missing files and incorrect relative paths.
-   Confirm that `app.py` runs in the intended branch.
-   Check that all required dependencies are listed in
    `requirements.txt`.

### A checkpoint fails to load

Confirm that the model architecture and checkpoint format match the
loading code in `app.py`.

## 13. Methodological Notes and Limitations

-   The current implementation is a data-assisted PINN trained using CFD
    observations and physics-based residual terms.
-   Reynolds number `Re = 100` is a working assumption in the current
    experiment; it should not be presented as verified dataset metadata
    unless independently confirmed.
-   The validation split is a random observation-level split. It does
    not, by itself, demonstrate generalisation to unseen time steps.
-   The physics-residual comparison uses 512 shared validation points.
    Interpret the reported residuals in that context.
-   Prediction accuracy and physics consistency are separate evaluation
    criteria. The baseline has slightly better overall prediction
    metrics in the recorded comparison, while the PINN has lower
    reported physics residuals on the shared sample.

## 14. Project Team

  -----------------------------------------------------------------------
  Member                              Responsibility
  ----------------------------------- -----------------------------------
  Syed Mohammed Tayab                 Team Lead, architecture, repository
                                      coordination and integration

  Manvi Asawa                         Dataset, EDA and preprocessing

  Jishnu Raj                          Baseline ML, backend/API and
                                      evaluation

  Yogesh Reddy                        PINN core, Streamlit dashboard and
                                      deployment/demo
  -----------------------------------------------------------------------

## 15. Reference

Raissi, M., Perdikaris, P., and Karniadakis, G. E. (2019).
"Physics-informed neural networks: A deep learning framework for solving
forward and inverse problems involving nonlinear partial differential
equations." *Journal of Computational Physics*, 378, 686--707.

https://doi.org/10.1016/j.jcp.2018.10.045
