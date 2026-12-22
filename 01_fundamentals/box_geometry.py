"""Bounding-box geometry utilities in xyxy pixel coordinates."""
from __future__ import annotations
import numpy as np

def box_area(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    wh = np.clip(boxes[:, 2:4] - boxes[:, 0:2], 0, None)
    return wh[:, 0] * wh[:, 1]

def pairwise_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return an IoU matrix with shape (len(a), len(b))."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

if __name__ == "__main__":
    gt = np.array([[10, 10, 50, 50]])
    pred = np.array([[20, 20, 60, 60], [0, 0, 5, 5]])
    print(pairwise_iou(pred, gt))
