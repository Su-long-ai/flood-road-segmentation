from __future__ import annotations

import argparse
import threading
from pathlib import Path
from typing import Callable

import cv2
import gradio as gr
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

from flood_core import assess_flood_coverage, overlay_mask
from modeling import load_model
from predict import logits_to_binary_mask

IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def create_inference_fn(
    checkpoint: Path,
    *,
    encoder: str | None = None,
    model_loader: Callable = load_model,
):
    """Create a callback that lazily loads the checkpoint on first inference."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    load_lock = threading.Lock()

    def get_model():
        nonlocal model
        if model is None:
            with load_lock:
                if model is None:
                    if not checkpoint.is_file():
                        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
                    model = model_loader(checkpoint, device, encoder_name=encoder)
        return model

    def infer(input_image: Image.Image | None):
        if input_image is None:
            return None, "No image provided."

        pil_image = input_image.convert("RGB")
        rgb = np.asarray(pil_image)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        tensor = IMAGE_TRANSFORM(pil_image).unsqueeze(0).to(device)
        active_model = get_model()
        with torch.no_grad():
            logits = active_model(tensor)
        mask = logits_to_binary_mask(logits)
        mask = cv2.resize(mask, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)

        assessment = assess_flood_coverage(mask)
        overlay = overlay_mask(bgr, mask)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        report = (
            f"Flood-mask coverage: {assessment.flood_ratio_percent:.2f}%\n"
            f"Visual coverage band: {assessment.risk_band.upper()}\n\n"
            f"{assessment.message}\n\n"
            "This is an image-coverage heuristic, not a calibrated water-depth, passability, or safety measurement."
        )
        return overlay_rgb, report

    return infer


def create_demo(checkpoint: Path, *, encoder: str | None = None) -> gr.Blocks:
    infer = create_inference_fn(checkpoint, encoder=encoder)

    with gr.Blocks(title="Flood Road Segmentation") as demo:
        gr.Markdown(
            "# Flood Road Segmentation\n"
            "Upload a road image to visualize the predicted flood mask. "
            "The reported band is a transparent image-coverage heuristic, not a physical depth estimate."
        )
        with gr.Row():
            source = gr.Image(type="pil", label="Road image")
            overlay = gr.Image(label="Segmentation overlay")
        report = gr.Textbox(label="Visual coverage report", lines=6)
        button = gr.Button("Run segmentation", variant="primary")
        button.click(infer, inputs=source, outputs=[overlay, report])
    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the Gradio flood-segmentation demo.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--encoder",
        default=None,
        help="Encoder override for legacy raw state-dict checkpoints; metadata checkpoints carry this automatically.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    create_demo(args.checkpoint, encoder=args.encoder).launch(server_name=args.host, server_port=args.port)
