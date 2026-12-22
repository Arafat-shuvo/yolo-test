"""Evaluate multiple checkpoints on the same validation split."""
import argparse
import json
from pathlib import Path
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None)
    p.add_argument("--output", default="model_comparison.json")
    a = p.parse_args()
    rows = []
    for weight in a.weights:
        metrics = YOLO(weight).val(data=a.data, split="val", imgsz=a.imgsz, device=a.device)
        rows.append({"weights": weight, **metrics.results_dict})
    Path(a.output).write_text(json.dumps(rows, indent=2, default=float))
    print(json.dumps(rows, indent=2, default=float))

if __name__ == "__main__":
    main()
