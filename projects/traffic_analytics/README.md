# Project 01 — Traffic Detection and Tracking

Detect road users and track individual objects in recorded traffic footage.

## Suggested classes
person, bicycle, car, motorcycle, bus, truck. Adapt to the chosen dataset.

## Pipeline
1. Select a licensed dataset and document camera/source metadata.
2. Split by video or camera, not random adjacent frames.
3. Train a pretrained detector and validate per class.
4. Run ByteTrack or another supported tracker.
5. Count line crossings with direction and region-of-interest rules.
6. Evaluate detection mAP and tracking metrics separately.

## Run
```bash
python scripts/train_detector.py --data datasets/traffic/data.yaml --epochs 100
python scripts/track_video.py --weights runs/detect/baseline/weights/best.pt --source traffic.mp4 --save
```

Audit occlusions, camera geometry, and duplicate tracks before treating counts as ground truth.
