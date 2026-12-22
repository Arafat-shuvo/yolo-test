"""Composable image augmentation helpers for detection datasets (Albumentations optional)."""
from __future__ import annotations
import random
from pathlib import Path
from typing import Any

def build_albumentations_pipeline(image_size: int = 640, train: bool = True):
    """Return an Albumentations pipeline; raises a clear error if not installed.

    Bounding boxes use YOLO normalized xywh and class IDs in label_fields.
    """
    try:
        import albumentations as A
    except ImportError as exc:
        raise RuntimeError("Install optional dependency: pip install albumentations") from exc
    transforms = [A.LongestMaxSize(max_size=image_size), A.PadIfNeeded(image_size, image_size, border_mode=0)]
    if train:
        transforms += [A.HorizontalFlip(p=0.5), A.RandomBrightnessContrast(p=0.2),
                       A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.15, rotate_limit=10, p=0.35)]
    return A.Compose(transforms, bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=0.15))

def seed_augmentation(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
