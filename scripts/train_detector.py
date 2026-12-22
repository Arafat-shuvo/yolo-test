"""Fine-tune a pretrained YOLO detector."""
import argparse
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolo26n.pt")
    p.add_argument("--data", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--project", default="runs/detect")
    p.add_argument("--name", default="baseline")
    p.add_argument("--patience", type=int, default=30)
    a = p.parse_args()
    YOLO(a.model).train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
        device=a.device, workers=a.workers, seed=a.seed, project=a.project,
        name=a.name, patience=a.patience, plots=True, deterministic=True)

if __name__ == "__main__":
    main()
