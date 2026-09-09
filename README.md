# Flood Road Segmentation

A compact computer-vision portfolio project for **binary road-flood semantic segmentation**. It includes deterministic dataset preparation, a DeepLabV3+ training pipeline, checkpointed inference, mask visualization, and a Gradio demo.

The public refactor keeps the claims aligned with what the code can support: it predicts a flood mask and reports the **fraction of visible image pixels classified as flood**. It deliberately does **not** convert that area into water depth in centimeters because this repository contains no camera-geometry or calibration evidence that would justify a physical depth measurement.

## What this project demonstrates

- DeepLabV3+ binary semantic segmentation with an EfficientNet encoder
- deterministic, seed-controlled train/validation preparation
- strict image/mask pairing before splitting
- BCE + Dice training objective and validation-loss checkpoint selection
- portable CLI paths instead of machine-specific directories
- metadata checkpoints that record the encoder architecture
- single-image inference with a visual segmentation overlay
- a Gradio UI whose model is loaded lazily on first inference
- lightweight offline tests for coverage logic and dataset preparation

## Repository layout

```text
Dataset_Cleaned.py   deterministic source-data pairing and train/val split
Dataset.py           validated PyTorch image/mask dataset
modeling.py          model construction and checkpoint load/save helpers
train.py             training and validation CLI
predict.py           single-image inference CLI
flood_core.py        pure coverage-band and overlay logic
app.py               Gradio demo
tests/               lightweight offline unit tests
requirements.txt     runtime dependencies
requirements-dev.txt lightweight test/lint dependencies
```

Model weights and training images are intentionally not committed.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Activate the virtual environment for your platform, then install runtime dependencies:

```bash
pip install -r requirements.txt
```

The dependency ranges are bounded because PyTorch, torchvision, `segmentation-models-pytorch`, and Gradio have version-sensitive APIs. A trained model may also require downloading the selected ImageNet encoder weights during training.

## Prepare a dataset

Source directories should contain road images and corresponding masks. The preparation script supports `.jpg`, `.jpeg`, and `.png` files. Legacy pairs such as `image_12.JPG` + `label_12.png` are recognized case-insensitively.

```bash
python Dataset_Cleaned.py --images path/to/images --labels path/to/labels --output data/prepared
```

Important behavior:

- every source image must have a mask before splitting begins;
- at least two verified pairs are required so both train and validation sets are non-empty;
- the split is deterministic for a fixed `--seed`;
- source extensions are preserved rather than relabeling file bytes as another format;
- the destination must be empty so stale files cannot silently contaminate a rerun.

Prepared layout:

```text
data/prepared/
├── train/
│   ├── images/
│   └── labels/
└── val/
    ├── images/
    └── labels/
```

## Train

```bash
python train.py --dataset data/prepared --output-dir runs/flood --epochs 50 --batch-size 8
```

Useful options include `--encoder`, `--learning-rate`, `--workers`, `--image-size`, and `--seed`.

Training uses:

- `DeepLabV3Plus`
- an ImageNet-pretrained encoder for training initialization
- `BCEWithLogitsLoss + DiceLoss`
- AdamW
- cosine learning-rate decay
- validation loss for selecting `runs/flood/best_model.pth`

The checkpoint stores the model state plus encoder metadata, training epoch, validation loss, image size, and seed. `modeling.py` also accepts older raw state-dict checkpoints; for those, pass `--encoder` explicitly when it differs from the default `efficientnet-b4`.

## Run single-image inference

```bash
python predict.py --image path/to/road.jpg --checkpoint runs/flood/best_model.pth --output outputs/prediction.jpg
```

The CLI writes the overlay image and prints a JSON report containing the segmented image-area percentage and a coarse visual coverage band.

## Launch the Gradio demo

```bash
python app.py --checkpoint runs/flood/best_model.pth
```

The server defaults to `127.0.0.1:7860`. Building the UI does not load the checkpoint; the model is loaded on the first inference request, so a missing/invalid checkpoint fails at the point it is actually needed rather than during module import.

## Tests and linting

The pure post-processing and dataset-preparation tests do not require model weights, external datasets, CUDA, or the heavy training stack.

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check .
python -m compileall -q .
```

Runtime training/inference still requires the packages in `requirements.txt` and a compatible checkpoint/dataset.

## Coverage band, not physical depth

`flood_core.assess_flood_coverage` maps the visible segmented area to three transparent demo bands:

```text
< 4%   -> low
< 22%  -> moderate
>= 22% -> high
```

These thresholds are an **image-coverage heuristic**, not calibrated measurements of water depth, road passability, emergency severity, or vehicle safety. Camera pose, perspective, occlusion, scene composition, domain shift, and segmentation error can all change the visible flood fraction.

The project should therefore be read as a semantic-segmentation and interface-engineering prototype, not as an emergency-response or traffic-control system.

## Data and artifact hygiene

Training images, labels, prepared datasets, checkpoints, virtual environments, and generated outputs are excluded from Git. If you publish a trained checkpoint separately, verify that the underlying dataset and pretrained-model licenses allow redistribution.

## License

MIT License. See `LICENSE`. Third-party datasets, pretrained encoders, and library dependencies retain their own licenses and terms.
