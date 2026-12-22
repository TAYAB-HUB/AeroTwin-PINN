# ✈️ AeroTwin: Physics-Informed Neural Networks for an Aerodynamic Digital Twin

> **Infotact Solutions | Data Science & Machine Learning Internship**  
> Ref No: ITS/DSML/1739  
> Duration: 05 Dec 2026 – 05 Jan 2027  
> Status: Private – Confidential Internship Project

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-red)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-orange)
![Status](https://img.shields.io/badge/Status-In_Progress-yellow)

## 📌 Project Overview

**AeroTwin** is an aerodynamic digital-twin prototype that uses neural networks to predict two-dimensional airflow around a cylinder.

The project explores how Physics-Informed Neural Networks (PINNs) can combine CFD simulation data with governing fluid-dynamics equations to predict:

- U velocity
- V velocity
- Pressure

The project compares two approaches:

1. **Baseline Neural Network:** Learns from supervised CFD data without physics-based loss.
2. **Physics-Informed Neural Network (PINN):** Combines supervised data loss with Navier–Stokes physics residual loss.

The objective is to investigate whether incorporating physical constraints improves the physical consistency of predictions.

## 🧠 Methodology

The PINN objective combines:

`Total Loss = Data Loss + λ × Physics Loss`

The physics loss incorporates residuals from:

- Continuity equation
- X-momentum equation
- Y-momentum equation

The current implementation is a **data-assisted PINN**, trained using CFD observations and physics-based regularization.

## 📊 Dataset

**Primary dataset:** Cylinder wake CFD dataset (`cylinder_nektar_wake.mat`).

| Property | Value |
|---|---:|
| Spatial points | 5,000 |
| Time steps | 200 |
| Total observations | 1,000,000 |
| Input variables | x, y, t |
| Output variables | u, v, p |

The Reynolds number of 100 is used as a working benchmark assumption and should be verified against the dataset provenance.

**Additional dataset:** UCI Airfoil Self-Noise dataset, used for supplementary data exploration.

## 📈 Model Evaluation

Both models were evaluated using a held-out observation-level validation split.

### Prediction performance

| Variable | Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| U velocity | Baseline NN | 0.007668 | 0.010298 | 0.998691 |
| U velocity | PINN | 0.007864 | 0.011035 | 0.998496 |
| V velocity | Baseline NN | 0.008004 | 0.010837 | 0.998435 |
| V velocity | PINN | 0.007692 | 0.010851 | 0.998430 |
| Pressure | Baseline NN | 0.002332 | 0.003232 | 0.999013 |
| Pressure | PINN | 0.002431 | 0.003425 | 0.998892 |

The baseline achieved slightly better overall prediction metrics, while the PINN achieved a slightly lower V-velocity MAE.

### Physics residual comparison

Both models were evaluated on the same 512 validation points.

The PINN showed lower mean absolute and RMS residuals for all three governing equations in this evaluation.

These results suggest improved physical consistency in the evaluated sample, although broader testing is needed.

## 🚀 Interactive Dashboard

The Streamlit dashboard provides:

- Model selection between PINN and Baseline NN
- Interactive x, y and time inputs
- U velocity, V velocity and pressure predictions
- Prediction-performance comparisons
- Navier–Stokes physics residual comparisons
- Dataset and methodology information

## 🛠️ Technology Stack

- Python
- NumPy and Pandas
- Matplotlib and Seaborn
- Scikit-learn
- PyTorch
- DeepXDE
- Streamlit
- Plotly

## 📁 Repository Structure

```text
AeroTwin-PINN/
│
├── aerotwin_outputs/
│   ├── aerotwin_pinn_checkpoint.pt
│   ├── baseline_nn_checkpoint.pt
│   ├── model_comparison.csv
│   ├── physics_comparison.csv
│   ├── physics_residuals.csv
│   ├── run_metadata.json
│   ├── training_history.csv
│   └── validation_metrics.csv
│
├── app.py
├── requirements.txt
├── README.md
├── WORK_DISTRIBUTION.md
├── LICENSE
├── cylinder_nektar_wake.mat
└── airfoil_self_noise.dat
```

## ⚙️ How to Run

### 1. Clone the repository

```bash
git clone https://github.com/TAYAB-HUB/AeroTwin-PINN.git
cd AeroTwin-PINN
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the dashboard

```bash
streamlit run app.py
```

Ensure the `aerotwin_outputs` folder and both model checkpoints are available before launching the dashboard.

## 👥 Project Team

| # | Member | Responsibility |
|---|---|---|
| 1 | Syed Mohammed Tayab | Team Lead, Architecture and Integration |
| 2 | Manvi Asawa | Dataset, Preprocessing, EDA and Physics |
| 3 | Jishnu Raj | Baseline Models and Evaluation |
| 4 | Yogesh | PINN Core, Model Training and Streamlit Dashboard |

## 📚 Reference

Raissi, M., Perdikaris, P., and Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378, 686–707.

https://doi.org/10.1016/j.jcp.2018.10.045

---

**© 2026 Team AeroTwin | Infotact Solutions Internship Project**

Private and confidential. For authorized project and evaluation use only.
