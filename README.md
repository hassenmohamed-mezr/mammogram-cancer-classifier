# Mammogram Cancer Classifier

An experimental binary classifier that maps a mammogram image to a 0/1 prediction. Its output is a mathematical prediction, not a medical assessment.

## Planned pipeline

Breast ROI crop -> ConvNeXt classifier -> probability -> threshold -> 0/1 label.

## Latest training results (2026-11-29)

The two-phase ConvNeXt-Tiny run selected **phase 2**. On the validation split,
its best weighted ROC-AUC was **0.7856** at epoch 2 (weighted PR-AUC: **0.1727**).
The phase-1 baseline reached weighted ROC-AUC **0.7687** at epoch 5 (weighted
PR-AUC: **0.1212**). Validation contained 3,505 images, including 174 positive
cases. These are validation metrics; the held-out test split has not been
evaluated, and the model is not validated for clinical use.

- Selected checkpoint: `weights/best.pt`
- Phase-1 comparison checkpoint: `weights/phase1_best.pt`
- Training configs and histories: `Output/training/`
- Selection summary: `Output/training/final/final.json`

The checkpoint files are local artifacts and are excluded from Git by
`.gitignore`; retain a separate copy when sharing or moving the project.

## Credits

The ROI (YOLOX) model is from the RSNA Breast Cancer Detection winning solution by dangnh0611: https://github.com/dangnh0611/kaggle_rsna_breast_cancer

## Disclaimer

Research/demo only. Not for clinical use.
