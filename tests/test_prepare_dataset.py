from pathlib import Path

import pytest

from Dataset_Cleaned import collect_pairs, prepare_dataset


def make_pair(image_dir: Path, label_dir: Path, index: int, *, image_suffix: str = ".JPG") -> None:
    (image_dir / f"image_{index}{image_suffix}").write_bytes(f"image-{index}".encode())
    (label_dir / f"label_{index}.PNG").write_bytes(f"mask-{index}".encode())


def test_collect_pairs_fails_when_a_mask_is_missing(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    make_pair(images, labels, 1)
    (images / "image_2.jpg").write_bytes(b"unpaired")

    with pytest.raises(ValueError, match="Missing masks"):
        collect_pairs(images, labels)


def test_prepare_dataset_splits_verified_pairs_and_preserves_extensions(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    output = tmp_path / "prepared"
    images.mkdir()
    labels.mkdir()
    for index in range(4):
        make_pair(images, labels, index, image_suffix=".png" if index == 3 else ".JPG")

    counts = prepare_dataset(images, labels, output, train_ratio=0.75, seed=7)

    assert counts == {"train": 3, "val": 1}
    assert len(list((output / "train" / "images").iterdir())) == 3
    assert len(list((output / "train" / "labels").iterdir())) == 3
    assert len(list((output / "val" / "images").iterdir())) == 1
    assert len(list((output / "val" / "labels").iterdir())) == 1
    assert all(path.suffix in {".jpg", ".png"} for path in (output / "train" / "images").iterdir())


def test_prepare_dataset_is_deterministic_for_a_fixed_seed(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    for index in range(6):
        make_pair(images, labels, index)

    output_a = tmp_path / "a"
    output_b = tmp_path / "b"
    prepare_dataset(images, labels, output_a, train_ratio=0.5, seed=42)
    prepare_dataset(images, labels, output_b, train_ratio=0.5, seed=42)

    def contents(root: Path, split: str) -> list[bytes]:
        return [path.read_bytes() for path in sorted((root / split / "images").iterdir())]

    assert contents(output_a, "train") == contents(output_b, "train")
    assert contents(output_a, "val") == contents(output_b, "val")


def test_prepare_dataset_refuses_nonempty_output(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    output = tmp_path / "prepared"
    images.mkdir()
    labels.mkdir()
    output.mkdir()
    (output / "stale.txt").write_text("stale", encoding="utf-8")
    make_pair(images, labels, 1)
    make_pair(images, labels, 2)

    with pytest.raises(FileExistsError, match="not empty"):
        prepare_dataset(images, labels, output)
