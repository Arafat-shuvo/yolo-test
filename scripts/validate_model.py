"""Evaluate a trained detector on a selected split."""
import argparse
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--split", choices=["val", "test", "train"], default="test")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None)
    a = p.parse_args()
    metrics = YOLO(a.weights).val(data=a.data, split=a.split, imgsz=a.imgsz,
                                  device=a.device, plots=True, save_json=True)
    print(metrics.results_dict)

if __name__ == "__main__":
    main()
