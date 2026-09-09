from __future__ import annotations

from pathlib import Path
from typing import Any

import segmentation_models_pytorch as smp
import torch

DEFAULT_ENCODER = "efficientnet-b4"
CHECKPOINT_FORMAT_VERSION = 1


def build_model(*, encoder_name: str = DEFAULT_ENCODER, pretrained: bool = False) -> torch.nn.Module:
    return smp.DeepLabV3Plus(
        encoder_name=encoder_name,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=1,
    )


def _torch_load(path: str | Path, device: torch.device) -> Any:
    """Load tensor-only checkpoints while remaining compatible with older PyTorch releases."""

    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    *,
    encoder_name: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "encoder_name": encoder_name,
        "state_dict": model.state_dict(),
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_model(
    checkpoint: str | Path,
    device: torch.device,
    *,
    encoder_name: str | None = None,
) -> torch.nn.Module:
    """Load a metadata checkpoint or a legacy raw state-dict checkpoint."""

    payload = _torch_load(checkpoint, device)
    checkpoint_encoder: str | None = None

    if isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
        checkpoint_encoder = payload.get("encoder_name")
    elif isinstance(payload, dict):
        state_dict = payload
    else:
        raise TypeError("Unsupported checkpoint payload; expected a state dict or metadata checkpoint")

    if checkpoint_encoder and encoder_name and checkpoint_encoder != encoder_name:
        raise ValueError(
            f"Checkpoint encoder is {checkpoint_encoder!r}, but {encoder_name!r} was requested. "
            "Use the checkpoint encoder or a compatible checkpoint."
        )

    resolved_encoder = encoder_name or checkpoint_encoder or DEFAULT_ENCODER
    model = build_model(encoder_name=resolved_encoder, pretrained=False).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model
