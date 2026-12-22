import importlib.util
from pathlib import Path
import numpy as np

module_path = Path(__file__).parents[1] / "01_fundamentals" / "box_geometry.py"
spec = importlib.util.spec_from_file_location("box_geometry", module_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def test_identical_boxes_have_iou_one():
    box = np.array([[0, 0, 10, 10]])
    assert np.isclose(module.pairwise_iou(box, box)[0, 0], 1.0)

def test_disjoint_boxes_have_iou_zero():
    a = np.array([[0, 0, 2, 2]])
    b = np.array([[3, 3, 5, 5]])
    assert np.isclose(module.pairwise_iou(a, b)[0, 0], 0.0)
