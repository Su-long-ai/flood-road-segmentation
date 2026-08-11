# Flood Road Segmentation

Road-flooding segmentation and visual risk reporting built with DeepLabV3+ and Gradio. The demo segments standing water in an uploaded roadway image, overlays the result, and presents a rule-based risk estimate.

## Contents

- `train.py` — trains the segmentation model
- `predict.py` — runs offline inference
- `app.py` — launches the Gradio interface
- `Dataset.py` — PyTorch dataset loader
- `Dataset_Cleaned.py` — dataset preparation helper

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

`app.py` expects a model file named `best_flood_model_epoch_50.pth` in this directory. Model weights and training data are deliberately excluded from Git. Publish them separately only when their dataset and model licenses permit it.

## Important limitation

The displayed depth and risk levels are heuristic visual estimates, not calibrated measurements. Do not use them for real-world traffic or emergency decisions.

