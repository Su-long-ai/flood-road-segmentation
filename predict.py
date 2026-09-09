from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

from flood_core import assess_flood_coverage, overlay_mask
from modeling import load_model

IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def logits_to_binary_mask(logits: torch.Tensor) -> np.ndarray:
    """Convert a [1, 1, H, W] binary-segmentation tensor to a 2-D uint8 mask."""

    if logits.ndim != 4 or logits.shape[0] != 1 or logits.shape[1] != 1:
        raise ValueError(f"Expected logits with shape [1, 1, H, W], got {tuple(logits.shape)}")
    probabilities = torch.sigmoid(logits[0, 0]).detach().cpu().numpy()
    return (probabilities > 0.5).astype(np.uint8)


def predict_mask(model, image_path: Path, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    original = cv2.imread(str(image_path))
    if original is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")

    with Image.open(image_path) as source_image:
        pil_image = source_image.convert("RGB")
        tensor = IMAGE_TRANSFORM(pil_image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
    mask = logits_to_binary_mask(logits)
    resized = cv2.resize(mask, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_NEAREST)
    return original, resized


def run_inference(
    image_path: Path,
    checkpoint: Path,
    output_path: Path,
    *,
    encoder: str | None = None,
) -> dict[str, object]:
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {image_path}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint, device, encoder_name=encoder)
    image, mask = predict_mask(model, image_path, device)
    assessment = assess_flood_coverage(mask)
    overlay = overlay_mask(image, mask)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), overlay):
        raise OSError(f"OpenCV failed to write output image: {output_path}")

    return {
        "flood_ratio_percent": round(assessment.flood_ratio_percent, 3),
        "risk_band": assessment.risk_band,
        "message": assessment.message,
        "output": str(output_path),
        "calibration_note": "Visual image-coverage heuristic only; not a physical water-depth or passability estimate.",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run flood-mask inference on one image.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/prediction.jpg"))
    parser.add_argument(
        "--encoder",
        default=None,
        help="Encoder override for legacy raw state-dict checkpoints; metadata checkpoints carry this automatically.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(run_inference(args.image, args.checkpoint, args.output, encoder=args.encoder), indent=2))
