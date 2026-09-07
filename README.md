# Flood Road Segmentation

A compact computer-vision prototype for segmenting road flooding from images and turning the segmentation mask into a visual risk report. The project uses a DeepLabV3+-style semantic-segmentation pipeline with a Gradio interface for interactive inference.

## What this project demonstrates

- semantic segmentation for road-flood regions
- PyTorch dataset preparation and training workflow
- offline prediction and mask visualization
- an interactive Gradio demo
- post-processing that overlays detected water regions and derives a heuristic risk summary

## Repository layout

```text
train.py             training entry point
predict.py           offline inference
app.py               Gradio demo and visual risk report
Dataset.py           dataset loader
Dataset_Cleaned.py   dataset preparation helper
requirements.txt     Python dependencies
```

Model weights and training data are intentionally not committed.

## Pipeline

```text
road image
   │
   ▼
segmentation model
   │
   ▼
flood mask
   │
   ├── mask overlay
   └── heuristic depth / risk summary
            │
            ▼
        Gradio UI
```

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Training

Prepare your dataset using the loaders/helpers in `Dataset.py` and `Dataset_Cleaned.py`, then run:

```bash
python train.py
```

The current inference scripts expect a checkpoint named:

```text
best_flood_model_epoch_50.pth
```

Keep checkpoints outside Git or download/copy them into the project locally.

## Inference

Offline inference:

```bash
python predict.py
```

Interactive demo:

```bash
python app.py
```

The Gradio interface accepts an uploaded roadway image, displays the segmentation overlay, and generates a visual risk summary.

## Data and model artifacts

Training images, labels, generated outputs, and model weights are excluded through `.gitignore`. If you publish a trained checkpoint separately, make sure the underlying dataset and pretrained weights permit redistribution.

## Limitations

The segmentation output can be useful for experimentation, but the reported depth/risk values are **heuristic visual estimates**, not calibrated physical measurements. Results depend strongly on camera viewpoint, image quality, scene geometry, training distribution, and the model checkpoint.

This project is a research/portfolio prototype and should not be used for emergency response, traffic control, or safety-critical decisions.

## License

MIT License. See `LICENSE`.
