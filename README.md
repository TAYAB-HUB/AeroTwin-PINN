# ✈️ AeroTwin: Physics-Informed Neural Networks (PINNs) for Aerodynamic Digital Twin

> **Infotact Solutions | Data Science & Machine Learning Internship**
> Ref No: ITS/DSML/1739 | Duration: 05 Dec 2026 - 05 Jan 2027 (1 Month)
> Status: Private - Confidential Internship Project

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-red)
![DeepXDE](https://img.shields.io/badge/DeepXDE-PINN-green)
![Streamlit](https://img.shields.io/badge/Streamlit-App-orange)
![Status](https://img.shields.io/badge/Status-In_Progress-yellow)

### 📌 Project Overview
**AeroTwin** is a surrogate Digital Twin for aerodynamics. Instead of running slow 10-hour CFD simulations every time, we build an AI model that **instantly predicts airflow (velocity u,v + pressure p)** around a cylinder/airfoil from inputs like `(x, y, Reynolds Number, Angle of Attack)`.

We compare two approaches:
1.  **Model A (Baseline):** XGBoost / Random Forest / Vanilla MLP - learns ONLY from data
2.  **Model B (AeroTwin PINN - Hero):** Neural Network + Physics Loss from Navier-Stokes equations - learns from DATA + PHYSICS

**Key Result We Prove:** PINN needs less data, respects physics, and generalizes to unseen Reynolds numbers better than normal ML.

`Total Loss = Data_Loss + Physics_Loss (Navier-Stokes Residual) + BC_Loss`

### 👥 Team - 4 Members (AI&DS)
| # | Name | Role | GitHub | Ownership |
|---|------|------|--------|-----------|
| 1 | Syed Mohammed Tayab | **Team Lead + Integrator** | [Tayab-hub](https://github.com/TAYAB-HUB) | Architecture, GitHub, Code Review, Mentor Updates, PPT + Integration |
| 2 | Manvi Asawa | **Data & Physics Lead** | [Manviasawa2005](https://github.com/Manviasawa2005) | Dataset, Preprocessing, EDA, Physics Notes, Contours |
| 3 | Jishnu Raj | **Baseline ML & Evaluation Lead** | [jisshnuuraj7](https://github.com/jisshnuuraj7) | Baseline Models, Metrics (MSE/RMSE/R2), Comparison Tables |
| 4 | Yogesh| **PINN Core + App Developer** | [Yogeshreddy18](https://github.com/Yogeshreddy18) | PINN Training (DeepXDE/PyTorch), Streamlit Dashboard |
### 📁 Project Structure
AeroTwin-PINN/
├── data/ # Dataset (or Drive link if >50MB) + data/README.md
├── notebooks/
│ ├── 00_pinn_practice.ipynb # PINN tutorial test
│ ├── 01_EDA.ipynb # EDA with 8-10 plots
│ ├── 02_baseline.ipynb # RF, XGBoost, MLP baseline
│ └── 03_PINN.ipynb # Main AeroTwin PINN model
├── src/
│ ├── preprocess.py # Cleaning + scaling pipeline
│ ├── pinn_model.py # PINN architecture
│ └── physics_loss.py # Navier-Stokes residual via autograd
├── app/
│ └── streamlit_app.py # AeroTwin Digital Twin Dashboard
├── results/
│ ├── baseline_metrics.csv
│ ├── final_comparison.csv
│ └── contours/ # True vs Predicted flow images
├── docs/
│ ├── AeroTwin_Report.pdf
│ ├── AeroTwin_PPT.pptx
│ └── physics_notes.md
├── requirements.txt
└── README.md

### 📊 Dataset
**Primary (for PINN):** 2D Flow Past Cylinder / NACA 0012 Airfoil - Synthetic CFD data via DeepXDE (inputs: x,y,t,Re | outputs: u,v,p)
**Secondary (for EDA + Regression):** UCI Airfoil Self-Noise Dataset

No large CSV in git. If file >50MB, upload to Google Drive and put link in `data/README.md`.

### 🚀 How to Run (For Evaluator / Teammate)
**1. Clone & Install**
```bash
git clone https://github.com/YOUR-USERNAME/AeroTwin-PINN.git
cd AeroTwin-PINN
pip install -r requirements.txt
© 2026 Team AeroTwin - Infotact Solutions Confidential. Keep Private till final evaluation on 05 Jan 2027.
