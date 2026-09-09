from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
MASK_SUFFIXES = {".png", ".jpg", ".jpeg"}


def _index_by_stem(directory: Path, suffixes: set[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        key = path.stem.lower()
        if key in result:
            raise ValueError(f"Duplicate stem in {directory}: {path.stem}")
        result[key] = path
    return result


class FloodDataset(Dataset):
    """Verified image/mask dataset using ``<root>/<split>/{images,labels}``."""

    def __init__(self, data_dir: str | Path, split: str = "train", *, image_size: int = 256):
        root = Path(data_dir)
        self.img_dir = root / split / "images"
        self.mask_dir = root / split / "labels"
        if not self.img_dir.is_dir() or not self.mask_dir.is_dir():
            raise FileNotFoundError(f"Expected image/label directories under {root / split}")
        if image_size <= 0:
            raise ValueError("image_size must be positive")

        images = _index_by_stem(self.img_dir, IMAGE_SUFFIXES)
        masks = _index_by_stem(self.mask_dir, MASK_SUFFIXES)
        if not images:
            raise ValueError(f"No images found in {self.img_dir}")

        missing = sorted(stem for stem in images if stem not in masks)
        if missing:
            preview = ", ".join(missing[:8])
            suffix = "..." if len(missing) > 8 else ""
            raise ValueError(f"Missing masks for {len(missing)} prepared image(s): {preview}{suffix}")

        orphan_masks = sorted(stem for stem in masks if stem not in images)
        if orphan_masks:
            preview = ", ".join(orphan_masks[:8])
            suffix = "..." if len(orphan_masks) > 8 else ""
            raise ValueError(f"Found {len(orphan_masks)} mask(s) without images: {preview}{suffix}")

        self.samples = [(images[stem], masks[stem]) for stem in sorted(images)]
        self.image_transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.mask_resize = transforms.Resize(
            (image_size, image_size), interpolation=transforms.InterpolationMode.NEAREST
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path = self.samples[idx]
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
            image_tensor = self.image_transform(image)
        with Image.open(mask_path) as source_mask:
            mask = source_mask.convert("L")
            resized_mask = self.mask_resize(mask)
            mask_array = np.asarray(resized_mask)

        mask_tensor = torch.from_numpy((mask_array > 0).astype(np.int64))
        return image_tensor, mask_tensor
