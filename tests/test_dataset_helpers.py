from pathlib import Path
import json
from yolo_research.class_balance import class_counts
from yolo_research.segmentation_checks import validate_polygon_labels
from yolo_research.pose_checks import validate_pose_labels
from yolo_research.convert_coco import coco_to_yolo


def test_class_counts(tmp_path):
    (tmp_path / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.2 0.2 0.1 0.1\n")
    report = class_counts(tmp_path)
    assert report["total"] == 2 and report["imbalance_ratio"] == 1


def test_polygon_and_pose_validation(tmp_path):
    polygon_dir = tmp_path / "polygon"
    polygon_dir.mkdir()
    (polygon_dir / "x.txt").write_text("0 0.1 0.1 0.9 0.1 0.5 0.9\n")
    assert validate_polygon_labels(polygon_dir)["valid"]

    pose_dir = tmp_path / "pose"
    pose_dir.mkdir()
    (pose_dir / "pose.txt").write_text("0 0.5 0.5 0.2 0.2 0.3 0.4 2\n")
    assert validate_pose_labels(pose_dir, 1)["valid"]


def test_coco_conversion(tmp_path):
    src = tmp_path / "coco.json"
    out = tmp_path / "labels"
    src.write_text(json.dumps({
        "images": [{"id": 1, "file_name": "img.jpg", "width": 100, "height": 50}],
        "categories": [{"id": 3, "name": "cat"}],
        "annotations": [{"image_id": 1, "category_id": 3, "bbox": [10, 5, 20, 10]}],
    }))
    mapping = coco_to_yolo(src, out)
    assert mapping == {3: 0}
    assert (out / "img.txt").exists()
    assert (out / "img.txt").read_text().startswith("0 0.2")
