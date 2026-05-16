# Diabetic Retinopathy AI 🔬

A deep learning pipeline for diabetic retinopathy severity classification using RetNet18 transfer learning and Grad-CAM explainability.

## Built by
Opoku — Doctor of Optometry student + AI developer  
Combining clinical optometry knowledge with medical imaging AI.

## What it does
- Classifies retinal fundus images into 5 DR severity levels
- No DR | Mild | Moderate | Severe | Proliferative
- Generates Grad-CAM heatmaps showing WHERE in the retina the model focused
- Handles class imbalance with weighted loss functions

## Tech Stack
- Python, PyTorch, torchvision
- ResNet18 (transfer learning)
- Grad-CAM (explainability)
- OpenCV, PIL, NumPy, Pandas, Matplotlib

## Dataset
Diabetic Retinopathy 224x224 dataset — 3,662 retinal fundus images across 5 severity classes.

## Results
| Model | Accuracy | Severe Recall | Proliferative Recall |
|-------|----------|---------------|----------------------|
| Baseline (no weights) | 75.6% | 0.26 | 0.22 |
| Weighted loss v1 | 63.8% | 0.94 | 0.35 |
| Weighted loss v2 (tuned) | 70.5% | 0.55 | 0.51 |

## Clinical Significance
Missing a Severe DR case means a patient loses vision. This pipeline prioritizes recall on dangerous classes over raw accuracy — because in medicine, a false negative costs more than a false positive.

## Grad-CAM Output
The model highlights the optic disc and surrounding vessels — clinically consistent with neovascularization patterns in severe and proliferative DR.
