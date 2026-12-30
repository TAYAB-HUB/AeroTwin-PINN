# AeroTwin – Final Validation and Handover Checklist

**Contributor:** Yogesh Reddy  
**Project:** AeroTwin – Physics-Informed Neural Networks for Cylinder-Wake Flow  
**Updated:** 30 December 2026

This checklist records final verification items for the PINN model and Streamlit dashboard. Mark an item complete only after personally checking it.

## 1. Model and evaluation

- [x] PINN model implemented in PyTorch.
- [x] Baseline neural network trained for comparison.
- [x] Validation metrics recorded (MAE, RMSE and R-squared).
- [x] Physics residuals compared on the same 512 validation points.
- [ ] Re-run inference from saved checkpoints in a clean runtime.
- [ ] Confirm the Reynolds-number assumption against the dataset source.
- [ ] Evaluate on held-out time steps before making temporal-generalization claims.

## 2. Dashboard verification

Live dashboard: https://aerotwin-pinn.streamlit.app/

- [ ] Confirm the app opens without errors.
- [ ] Test the interactive x, y and time inputs.
- [ ] Check that both PINN and baseline predictions update correctly.
- [ ] Check that performance and physics-residual charts display the recorded results.
- [ ] Confirm that displayed labels and units are clear.

## 3. Repository and handover

Repository: https://github.com/TAYAB-HUB/AeroTwin-PINN

- [ ] Confirm the latest notebook and `app.py` are present on the intended branch.
- [ ] Confirm checkpoint and CSV output files are present in `aerotwin_outputs/`.
- [ ] Confirm `requirements.txt` contains the dependencies needed by the app.
- [ ] Review the README and methodology document for consistency with the final results.
- [ ] Coordinate branch integration with the team lead; do not push directly to `main`.

## 4. Recorded evaluation summary

The baseline model achieved slightly better overall prediction accuracy in the recorded comparison. The PINN had lower physics-residual MAE on the same 512 evaluated points:

| Equation | PINN MAE | Baseline MAE |
|---|---:|---:|
| Continuity | 0.019848 | 0.025882 |
| X-momentum | 0.011965 | 0.013931 |
| Y-momentum | 0.013622 | 0.014077 |

These results support a limited conclusion about physics consistency on the evaluated sample. They do not establish generalization to unseen time steps or other flow conditions.

## 5. Handover note

Complete the checks above, record any issues found, and share the verified status with the team lead before final integration. This checklist is a tracking document; unchecked items are not claimed as completed.
