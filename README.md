# Mammogram Cancer Classifier

An experimental binary classifier that maps a mammogram image to a 0/1 prediction. Its output is a mathematical prediction, not a medical assessment.

## Planned pipeline

Breast ROI crop -> ConvNeXt classifier -> probability -> threshold -> 0/1 label.

## Inference API and web UI

The app entry point is `src.infer.predict_mammogram`; the FastAPI service and
same-origin web UI are in `api/mammo_api.py` and `web/index.html`.

1. The model bundle is available at `weights/himdal_mammo_bundle.pt`. It can
   be regenerated with `notebooks/05_package_and_predict.ipynb`.
2. Install dependencies with `pip install -r requirements.txt`. This installs
   CUDA-enabled PyTorch (CUDA 13.0) and requires a compatible NVIDIA driver.
3. Clone the credited YOLOX solution (branch `reproduce`) to
   `external/kaggle_rsna_breast_cancer`. Its checkpoint is already at
   `external/yolox_nano_416_roi_torch.pth`. The app uses these default paths;
   `HIMDAL_WINNER` and `HIMDAL_YOLOX` can override them. Without the source
   clone, it uses the less reliable Otsu fallback.
4. Start the local service with `uvicorn api.mammo_api:app`. Open
   `http://127.0.0.1:8000`. The CLI is available with
   `python -m src.predict_cli IMAGE --decision balanced`.

On Windows, the checked Python 3.14 setup can be used directly:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
git clone --depth 1 -b reproduce https://github.com/dangnh0611/kaggle_rsna_breast_cancer.git external\kaggle_rsna_breast_cancer
.\.venv\Scripts\python.exe -m uvicorn api.mammo_api:app --host 127.0.0.1 --port 8000
```

The clone command is only needed if `external/kaggle_rsna_breast_cancer` is
absent. Inference does not require the training dataset; provide a DICOM, PNG,
or JPG mammogram to analyze. Models use CUDA by default; startup fails with a
clear error if CUDA is unavailable rather than silently falling back to CPU.
For an intentional CPU-only run, set `$env:HIMDAL_DEVICE = "cpu"` before
starting the service.

The browser UI stores session details and message history in local storage.
Use synthetic data only until suitable privacy and security controls are in
place. The clinical-risk form uses demo values, not a validated risk model.

Grad-CAM boxes show model attention, not verified lesion locations. Evaluation
metrics below refer to the training/evaluation run noted, not clinical
performance.

## Packaging and prediction

The stage-5/6 inference code is in `src/bundle.py`, `src/predictor.py`,
`src/predict_cli.py`, and `src/gradcam.py`. The notebook
`notebooks/05_package_and_predict.ipynb` builds a bundle containing model weights,
preprocessing settings, calibration, and decision thresholds. The current
bundle is stored at `weights/himdal_mammo_bundle.pt`; full-image DICOM
prediction with YOLOX also requires the external ROI source code and checkpoint.

Grad-CAM boxes are visual explanations, not validated lesion locations. This
inference path has not yet been validated clinically.

## Latest training results (2026-11-29)

The two-phase ConvNeXt-Tiny run selected **phase 2**. On the validation split,
its best weighted ROC-AUC was **0.7856** at epoch 2 (weighted PR-AUC: **0.1727**).
The phase-1 baseline reached weighted ROC-AUC **0.7687** at epoch 5 (weighted
PR-AUC: **0.1212**). Validation contained 3,505 images, including 174 positive
cases. A prior stage-4 evaluation reported test weighted ROC-AUC **0.7738**
and balanced-threshold PPV **0.051**; those results have not been verified on
the selected phase-2 checkpoint. No result here establishes clinical
performance.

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
