"""Export a trained checkpoint for deployment."""
import argparse
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--format", choices=["onnx", "torchscript", "openvino", "engine"], default="onnx")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--half", action="store_true")
    a = p.parse_args()
    print("Exported:", YOLO(a.weights).export(format=a.format, imgsz=a.imgsz, half=a.half))

if __name__ == "__main__":
    main()
