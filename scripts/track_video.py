"""Track objects in a video or webcam stream."""
import argparse
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="yolo26n.pt")
    p.add_argument("--source", required=True, help="video path or webcam index")
    p.add_argument("--tracker", default="bytetrack.yaml")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    source = int(a.source) if a.source.isdigit() else a.source
    model = YOLO(a.weights)
    for result in model.track(source=source, tracker=a.tracker, conf=a.conf,
                              persist=True, stream=True, save=a.save):
        if result.boxes is not None and result.boxes.id is not None:
            print("Track IDs:", result.boxes.id.int().cpu().tolist())

if __name__ == "__main__":
    main()
