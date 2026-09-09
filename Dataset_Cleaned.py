from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
MASK_SUFFIXES = {".png", ".jpg", ".jpeg"}


def _files_by_stem(directory: Path, suffixes: set[str]) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {directory}")

    result: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        key = path.stem.lower()
        if key in result:
            raise ValueError(f"Duplicate stem in {directory}: {path.stem}")
        result[key] = path
    return result


def _find_mask(image_path: Path, masks: dict[str, Path]) -> Path | None:
    stem = image_path.stem.lower()
    candidates = [stem]
    if stem.startswith("image_"):
        candidates.append(f"label_{stem.removeprefix('image_')}")
    for candidate in candidates:
        if candidate in masks:
            return masks[candidate]
    return None


def collect_pairs(image_dir: Path, label_dir: Path) -> list[tuple[Path, Path]]:
    images = _files_by_stem(image_dir, IMAGE_SUFFIXES)
    masks = _files_by_stem(label_dir, MASK_SUFFIXES)
    if not images:
        raise ValueError(f"No supported images found in {image_dir}")

    pairs: list[tuple[Path, Path]] = []
    missing: list[str] = []
    for image_path in images.values():
        mask_path = _find_mask(image_path, masks)
        if mask_path is None:
            missing.append(image_path.name)
        else:
            pairs.append((image_path, mask_path))

    if missing:
        preview = ", ".join(missing[:8])
        suffix = "..." if len(missing) > 8 else ""
        raise ValueError(f"Missing masks for {len(missing)} image(s): {preview}{suffix}")
    if len(pairs) < 2:
        raise ValueError("At least two image/mask pairs are required for train/validation splitting")
    return pairs


def _require_empty_output(output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Use a new/empty directory to avoid stale split files."
        )
    output_dir.mkdir(parents=True, exist_ok=True)


def prepare_dataset(
    image_dir: Path,
    label_dir: Path,
    output_dir: Path,
    *,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> dict[str, int]:
    """Create a deterministic train/validation split from verified image/mask pairs."""

    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")

    pairs = collect_pairs(image_dir, label_dir)
    _require_empty_output(output_dir)

    rng = random.Random(seed)
    rng.shuffle(pairs)
    split_index = max(1, min(len(pairs) - 1, int(len(pairs) * train_ratio)))
    groups = {"train": pairs[:split_index], "val": pairs[split_index:]}

    copied: dict[str, int] = {}
    for split, split_pairs in groups.items():
        out_images = output_dir / split / "images"
        out_labels = output_dir / split / "labels"
        out_images.mkdir(parents=True, exist_ok=True)
        out_labels.mkdir(parents=True, exist_ok=True)

        for index, (image_path, label_path) in enumerate(split_pairs):
            stem = f"{index:05d}"
            shutil.copy2(image_path, out_images / f"{stem}{image_path.suffix.lower()}")
            shutil.copy2(label_path, out_labels / f"{stem}{label_path.suffix.lower()}")
        copied[split] = len(split_pairs)

    return copied


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a deterministic flood-segmentation train/validation split.")
    parser.add_argument("--images", type=Path, required=True, help="Source image directory")
    parser.add_argument("--labels", type=Path, required=True, help="Source mask directory")
    parser.add_argument("--output", type=Path, required=True, help="Empty destination dataset root")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = prepare_dataset(args.images, args.labels, args.output, train_ratio=args.train_ratio, seed=args.seed)
    print(f"Prepared train={result['train']} val={result['val']} verified image/mask pairs under {args.output}")
