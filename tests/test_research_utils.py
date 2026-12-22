import numpy as np
from yolo_research.boxes import box_iou
from yolo_research.calibration import expected_calibration_error
from yolo_research.error_analysis import summarize_errors
from yolo_research.group_split import group_split


def test_box_iou():
    assert np.allclose(box_iou([0, 0, 2, 2], [[0, 0, 2, 2], [2, 2, 3, 3]]), [1, 0])


def test_ece_perfect_calibration():
    # Confidence equals empirical correctness in each occupied bin.
    assert expected_calibration_error([0.0, 1.0], [0, 1], bins=2) == 0.0


def test_ece_detects_miscalibration():
    assert np.isclose(expected_calibration_error([0.2, 0.8], [0, 1], bins=2), 0.2)


def test_error_summary():
    got = summarize_errors([[0, 0, 1, 1]], [0], [[0, 0, 1, 1], [2, 2, 3, 3]], [0, 0])
    assert got["true_positive"] == 1 and got["false_negative"] == 1


def test_group_split_has_no_overlap():
    groups = ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e",
              "f", "f", "g", "g", "h", "h", "i", "i", "j", "j"]
    train, val, test = group_split(groups, test_size=0.2, val_size=0.2, random_state=4)
    sets = [{groups[i] for i in part} for part in (train, val, test)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
