# INFOTACT SOLUTIONS - Work Distribution Document
### Standard Operating Procedures v1.1 | Team-Based Execution | Mandatory GitHub Compliance

> **Project 1 - Month 1:** "AeroTwin": Physics-Informed Neural Networks (PINNs)
> **Ref No:** ITS/DSML/1739 | **Domain:** Data Science & Machine Learning
> **Role:** Data Associate L1. Intern
> **Program Cycle:** 05 Dec 2026 to 04 Jan 2027 (Month 1: Project 1)
> **Repo:** AeroTwin-PINN (Private) | **Version:** 1.0 | **Date:** 05 Dec 2026
> **Status:** Submitted for Mid Review (20th-27th Dec)

This document is submitted as per SOP Section 10, Reminder #10.

---

## 1. PROJECT SELECTION (As per SOP Section 1)

Our team will complete 2 out of 3 projects. This document covers Month 1.
- **Month 1 (05 Dec - 04 Jan): Project 1 = AeroTwin PINN** - 4 Week-wise Implementations
- **Month 2 (05 Jan - 04 Feb): Project 2 = To be assigned** - All 4 members will contribute

**AeroTwin Objective:** Build a surrogate Digital Twin that predicts airflow (u,v,p) from (x,y,t,Re,Angle) using PINN with Navier-Stokes physics loss. Baseline (XGBoost/MLP) vs PINN comparison + Streamlit Live Twin.

**SOP Mapping for DS/ML to Review Checklist:**
- Database = `data/` (UCI Airfoil Self-Noise.dat + cylinder_nektar_wake.mat via Drive link + preprocessed CSV)
- Backend/API = `src/` (preprocess.py, pinn_model.py, physics_loss.py, predict.py)
- Frontend = `app/streamlit_app.py` (EDA Dashboard, Model Compare, Live Twin)
- Advanced Feature = Physics-informed loss + low-data generalization + live deployment

## 2. TEAM COMPOSITION & BRANCH RULES (As per SOP 4.2, 4.3, 9)

Main branch is only for progress tracking via merges. No direct commits to main. Solo-worker rule does not apply (we are 4 active).

| # | Name | Role | Branch Name (OWN) | GitHub Username | Key Ownership |
|---|------|------|-------------------|-----------------|---------------|
| 1 | **Syed Mohammed Tayab** | **Team Lead + Integrator** | `syed-lead` | Tayab-hub | Repo Mgmt, Dashboard Integration, Branch Merges, Architecture, Report + PPT, Review Attendance, Lag Reporting |
| 2 | **Manvi Asawa** | Data & Documentation Lead | `manvi-data` | Manviasawa2005| Dataset, EDA, Preprocessing, Visualizations, Report Sec 1-3 |
| 3 | **Jishnu Raj** | ML & Backend Lead | `jishnu-ml` | jisshnuuraj7 | Baseline ML, Backend src/, Metrics, Evaluation CSV |
| 4 | **Yogesh** | PINN & Frontend Lead | `yogesh-pinn` | Yogeshreddy18 | PINN Core, Streamlit Frontend, Deployment/Demo, Physics Notes |

**Commit Rule Acknowledged:**
- Mid Review: Team needs commits on 10 different days in last 14 days. Each member commits in OWN branch.
- Final Review: Team needs commit EVERY SINGLE DAY for 20 days (no gaps). Each member commits in OWN branch.
- Valid: Code, Docs, README, Config, Assets (plots), Merge (by Lead only). Invalid: Empty, single-char, duplicate, spam.
- Team Lead merges individual branches to main every 2 days.

Dashboard: Repo will be connected once Infotact credentials received via email/WhatsApp.

Communication: Dedicated WhatsApp Group `AeroTwin-PINN`. Response within 24 hrs. No response for 48 hrs = Unresponsive -> Lead reports to mentor with screenshots per SOP Sec 7.

## 3. WEEK-WISE IMPLEMENTATION BREAKDOWN

### WEEK 1: Phase 1 [05th to 11th Dec] - Setup + Data Foundation
**Target for Mid Review Part 1**

**Syed Mohammed Tayab (syed-lead):**
- HOW: Create private repo, add 3 collaborators, push folders `data/ notebooks/ src/ app/ results/ docs/`, `requirements.txt`, `README.md`, create this WORK_DISTRIBUTION.md
- WHAT: Merge all to main on 11th, connect dashboard, create WhatsApp group
- FILE: `README.md`, `WORK_DISTRIBUTION.md`, `requirements.txt`

**Manvi Asawa (manvi-data):**
- HOW: Download UCI Airfoil `airfoil_self_noise.dat` (1503 rows), load with pandas
- WHAT: Start `notebooks/01_EDA.ipynb` - info(), describe(), nulls + 5 plots (Sound dist, Angle vs Sound, Velocity vs Sound, heatmap, outliers). Create `data/README.md` with sources
- FILE: `notebooks/01_EDA.ipynb`, `data/README.md`

**Jishnu Raj (jishnu-ml):**
- HOW: Build preprocessing pipeline in Colab/VS Code
- WHAT: Create `src/preprocess.py` - train_test_split + StandardScaler + outlier handling, dummy LinearRegression test
- FILE: `src/preprocess.py`

**Yogesh (yogesh-pinn):**
- HOW: On Colab T4 GPU, `!pip install deepxde`, download `cylinder_nektar_wake.mat`
- WHAT: Create `notebooks/00_pinn_practice.ipynb` - run Burgers tutorial 5000 steps, save loss curve. Create `docs/physics_notes.md` (Navier-Stokes 1 page)
- FILE: `notebooks/00_pinn_practice.ipynb`, `docs/physics_notes.md`

### WEEK 2: Phase 2 [12th to 18th Dec] - Baseline + PINN Prototype
**Target: Ready for MID REVIEW (20-27 Dec checks Week 1+2)**

**Manvi:**
- HOW: Complete EDA to 10 plots, generate clean CSV
- WHAT: Finish `01_EDA.ipynb`, write `docs/EDA_findings.md`, save `data/preprocessed_train.csv`
- FILE: `results/plots/`, `docs/EDA_findings.md`

**Jishnu:**
- HOW: X=[Frequency,Angle,Chord,Velocity,Thickness], y=Sound. Train RF, XGBoost, MLP, GridSearch
- WHAT: Build `notebooks/02_baseline.ipynb`, metrics MSE/RMSE/R2, save `results/baseline_metrics.csv` + `model.pkl` + True vs Pred plot
- FILE: `notebooks/02_baseline.ipynb`, `results/baseline_metrics.csv`

**Yogesh + Syed Support:**
- HOW: Steady cylinder flow, Input (x,y), Output (u,v,p). Net 6x50 tanh, Adam 1e-3, 10k epochs night run on Colab, save checkpoints every 2000
- WHAT: Build `notebooks/03_PINN.ipynb` v1, plot data_loss vs physics_loss vs bc_loss, save first contour `true_vs_pinn.png`
- FILE: `notebooks/03_PINN.ipynb`, `src/pinn_model.py`, `src/physics_loss.py`

**Syed:**
- HOW: Daily merge to main, ensure 10-day commit streak (09-22 Dec)
- WHAT: Mid PPT 8 slides draft + Mid Social Media Video script (30 sec per member) + Mid Viva Q&A prep
- FILE: `docs/Mid_Review_PPT.pptx` (draft)

### WEEK 3: Phase 3 [19th to 25th Dec] - Twin Integration + Evaluation
**Target for Final Review Part 1. NO GAPS - Even 25th Dec needs light doc commit**

**Yogesh:**
- HOW: `streamlit run app/streamlit_app.py` test locally
- WHAT: Build `app/streamlit_app.py` - Page1 EDA Dashboard, Page2 Model Compare (table + contours side-by-side), Page3 Live Twin (Re 50-500 + Time sliders -> Predict)
- FILE: `app/streamlit_app.py`

**Jishnu:**
- HOW: Compare models on same test set + unseen Re test
- WHAT: Create `src/predict.py` API (input x,y,Re -> output u,v,p), create `results/final_comparison.csv` [Model|MSE|R2|Data Needed|PDE Residual|Time] + 2 killer graphs (data-efficiency, loss convergence)
- FILE: `src/predict.py`, `results/final_comparison.csv`

**Manvi:**
- HOW: Collect all plots for report
- WHAT: Final visualizations + start `docs/AeroTwin_Report.pdf` Sec 1-3 (Intro, Dataset, Methodology) with citations to avoid plagiarism
- FILE: `docs/` report draft

**Syed:**
- HOW: Integrate model.pkl + PINN weights into app, test Frontend+Backend integration
- WHAT: Ensure dashboard shows 4 active, submit Lag Report if behind, mentor update
- FILE: Merged `main` with working app

### WEEK 4: Phase 4 [26th Dec to 04th Jan] - Packaging + Final Review
**Target: FINAL REVIEW (05-10 Jan checks Week 3+4). CODE FREEZE after 28th Dec**

**26-28 Dec Freeze (Syed):**
- Lock logic, rename files properly, check requirements.txt fresh install, merge all to main

**Manvi + Jishnu:**
- WHAT: Final `docs/AeroTwin_Report.pdf` 25-30 pages - Abstract, Intro, Data+EDA, Methodology diagram, Results tables, App screenshots, Conclusion/Limitation/Future, Appendix (GitHub graph screenshot, WhatsApp proof, attendance)
- Ensure original, no plagiarism

**Yogesh + Syed:**
- WHAT: Final `docs/AeroTwin_PPT.pptx` 12 slides + Live Demo rehearsal + backup video. Roles: Syed-Problem+Arch, Manvi-Data+EDA, Jishnu-Baseline+Metrics, Yogesh-PINN+Demo (2 min each). Shoot Final Social Media Video (5 marks)
- FILE: PPT + demo link

**30 Dec - 04 Jan Daily Docs Commits (ALL):**
- README update, PPT add, report PDF add, bug fix, demo link - to maintain 20-day everyday rule including 1st Jan

**Final Review Day (05-10 Jan):**
- All 4 MUST attend (5 marks). Show: GitHub 4 branches + green daily boxes, Streamlit live, Report, metrics CSV. Viva: What is PINN? Why tanh? Explain Navier-Stokes residual? Individual contribution?


---
**Declaration:** We 4 have read SOP v1.1 and agree to commit DAILY to OWN branch, respond within 24 hrs, and attend both reviews.

**Team Lead Sign:** Syed Mohammed Tayab (syed-lead) - Responsible for merges & dashboard
**Date:** 05 Dec 2026
