"""Basic structural checks for a YOLO detection dataset."""
import argparse
from pathlib import Path
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    a = p.parse_args()
    cfg_path = Path(a.data).resolve()
    cfg = yaml.safe_load(cfg_path.read_text())
    root = Path(cfg.get("path", cfg_path.parent))
    if not root.is_absolute():
        root = (cfg_path.parent / root).resolve()
    names = cfg.get("names", {})
    class_count = len(names)
    errors = warnings = 0
    print("Classes:", names)
    for split in ("train", "val", "test"):
        rel = cfg.get(split)
        if not rel:
            continue
        image_dir = Path(rel)
        image_dir = image_dir if image_dir.is_absolute() else root / image_dir
        if not image_dir.exists():
            print(f"[ERROR] Missing {split} directory: {image_dir}")
            errors += 1
            continue
        # Standard YOLO layout: images/... maps to labels/...
        parts = list(image_dir.parts)
        if "images" in parts:
            parts[parts.index("images")] = "labels"
            label_dir = Path(*parts)
        else:
            label_dir = image_dir.parent / "labels" / image_dir.name
        images = [f for f in image_dir.rglob("*") if f.suffix.lower() in IMAGE_EXTS]
        print(f"{split}: {len(images)} images")
        for image in images:
            label = label_dir / (image.stem + ".txt")
            if not label.exists():
                warnings += 1
                continue
            for line_no, line in enumerate(label.read_text().splitlines(), 1):
                fields = line.split()
                if len(fields) != 5:
                    print(f"[ERROR] {label}:{line_no}: expected 5 fields")
                    errors += 1
                    continue
                try:
                    cls = int(fields[0])
                    x, y, w, h = map(float, fields[1:])
                    if cls < 0 or cls >= class_count:
                        raise ValueError("class id outside names range")
                    if not all(0 <= v <= 1 for v in (x, y, w, h)) or w <= 0 or h <= 0:
                        raise ValueError("coordinates must be normalized; width/height > 0")
                except ValueError as exc:
                    print(f"[ERROR] {label}:{line_no}: {exc}")
                    errors += 1
    print(f"Finished: {errors} errors, {warnings} missing-label warnings")
    raise SystemExit(1 if errors else 0)

if __name__ == "__main__":
    main()
