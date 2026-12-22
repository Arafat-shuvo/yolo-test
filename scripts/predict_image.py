"""Run inference on one image or a directory."""
import argparse
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolo26n.pt")
    p.add_argument("--source", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default=None, help="e.g. 0 or cpu")
    p.add_argument("--save-txt", action="store_true")
    args = p.parse_args()
    model = YOLO(args.model)
    results = model.predict(source=args.source, imgsz=args.imgsz, conf=args.conf,
                            device=args.device, save=True, save_txt=args.save_txt)
    for result in results:
        count = 0 if result.boxes is None else len(result.boxes)
        print(f"{result.path}: {count} detections")

if __name__ == "__main__":
    main()
