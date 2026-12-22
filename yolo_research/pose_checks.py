"""Basic validation for normalized Ultralytics YOLO pose labels."""
from pathlib import Path


def validate_pose_labels(label_dir, keypoint_count):
    """Validate class, bbox, and (x, y, visibility) keypoint values.

    YOLO pose rows have the layout:
    class_id x_center y_center width height (x y visibility) * keypoint_count
    """
    if not isinstance(keypoint_count, int) or keypoint_count < 1:
        raise ValueError("keypoint_count must be a positive integer")

    errors = []
    rows = 0
    expected = 5 + 3 * keypoint_count

    for path in Path(label_dir).rglob("*.txt"):
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            rows += 1
            parts = line.split()
            if len(parts) != expected:
                errors.append(
                    f"{path}:{line_number}: expected {expected} values, got {len(parts)}"
                )
                continue

            try:
                values = [float(value) for value in parts]
            except ValueError:
                errors.append(f"{path}:{line_number}: non-numeric value")
                continue

            if not values[0].is_integer() or values[0] < 0:
                errors.append(f"{path}:{line_number}: class_id must be a non-negative integer")

            # Bounding-box center and dimensions are normalized to [0, 1].
            if any(value < 0 or value > 1 for value in values[1:5]):
                errors.append(f"{path}:{line_number}: bbox values must be normalized to [0, 1]")

            for index in range(keypoint_count):
                x, y, visibility = values[5 + 3 * index : 8 + 3 * index]
                if not (0 <= x <= 1 and 0 <= y <= 1):
                    errors.append(
                        f"{path}:{line_number}: keypoint coordinates must be normalized to [0, 1]"
                    )
                if not visibility.is_integer() or visibility not in (0, 1, 2):
                    errors.append(
                        f"{path}:{line_number}: visibility must be 0, 1, or 2"
                    )

    return {"rows": rows, "errors": errors, "valid": not errors}
