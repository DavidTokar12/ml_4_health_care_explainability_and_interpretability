from enum import StrEnum
from pathlib import Path

import torch

from PIL import Image
from PIL import ImageOps
from torchvision import transforms


PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
CHEST_XRAY_DIR: Path = DATA_DIR / "chest_xray"

# Target size: 512x512.
IMAGE_SIZE: int = 512


class PneumoniaLabel(StrEnum):
    NORMAL = "NORMAL"
    PNEUMONIA = "PNEUMONIA"


LABEL_MAP: dict[str, int] = {
    PneumoniaLabel.NORMAL: 0,
    PneumoniaLabel.PNEUMONIA: 1,
}


def _pad_to_square(img: Image.Image) -> Image.Image:
    """Pad a PIL image to a square using its longest side, filling with black.

    Preserves aspect ratio exactly — no distortion. Black padding is clinically
    neutral and adds no spurious signal.
    """
    w, h = img.size
    max_side = max(w, h)
    delta_w = max_side - w
    delta_h = max_side - h
    padding = (delta_w // 2, delta_h // 2, delta_w - delta_w // 2, delta_h - delta_h // 2)
    return ImageOps.expand(img, padding, fill=0)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_split(split_dir: Path) -> tuple[list[Path], list[int]]:
    """Load all image paths and integer labels from a split directory."""
    paths, labels = [], []
    for label_name, label_int in LABEL_MAP.items():
        class_dir = split_dir / label_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class directory not found: {class_dir}")
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() in {".jpeg", ".jpg", ".png"}:
                paths.append(img_path)
                labels.append(label_int)
    return paths, labels


def load_chest_xray_splits(
    data_dir: Path = CHEST_XRAY_DIR,
) -> tuple[
    list[Path],
    list[int],
    list[Path],
    list[int],
    list[Path],
    list[int],
]:
    """Return (train_paths, train_labels, val_paths, val_labels, test_paths, test_labels).

    Labels: 0 = NORMAL, 1 = PNEUMONIA.
    No preprocessing applied — raw paths returned for downstream transforms.
    """
    train_paths, train_labels = _load_split(data_dir / "train")
    val_paths, val_labels = _load_split(data_dir / "val")
    test_paths, test_labels = _load_split(data_dir / "test")

    print(
        f"Train: {len(train_paths)} images "
        f"({sum(train_labels)} pneumonia / {len(train_labels) - sum(train_labels)} normal)"
    )
    print(
        f"Val:   {len(val_paths)} images "
        f"({sum(val_labels)} pneumonia / {len(val_labels) - sum(val_labels)} normal)"
    )
    print(
        f"Test:  {len(test_paths)} images "
        f"({sum(test_labels)} pneumonia / {len(test_labels) - sum(test_labels)} normal)"
    )

    return train_paths, train_labels, val_paths, val_labels, test_paths, test_labels


def load_image_tensor(
    path: Path,
    clean: bool = True,
) -> torch.Tensor:
    """Load a single chest X-ray image and return a torch tensor (C, H, W).

    Args:
        path:  Path to the image file.
        clean: If True (default), applies grayscale → pad-to-square → 512×512
               resize → ToTensor(). If False, returns the raw PIL image converted
               to a tensor with no resizing or colour conversion (useful for EDA).
    """
    img = Image.open(path).convert("RGB")
    if clean:
        t = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Lambda(_pad_to_square),
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
        ])
        return t(img)
    return transforms.ToTensor()(img)