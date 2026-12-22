# YOLO Learning Roadmap

## Stage 1 — Understand the task
- Classification predicts one label for an image.
- Detection predicts a class and bounding box for each object.
- Instance segmentation predicts a separate mask for each object.
- Pose estimation predicts keypoints.
- OBB predicts rotated boxes for oriented objects.
- Tracking associates detections across frames.

## Stage 2 — Understand outputs
A detection commonly contains a class, confidence score, and box. In xyxy format, a box is (x1, y1, x2, y2). Coordinates may be pixel-based or normalized depending on the API and data format.

## Stage 3 — Dataset quality
Define annotation rules, keep class IDs stable, check corrupt images and invalid boxes, and split by independent source groups to prevent leakage.

## Stage 4 — Baseline
Start with pretrained small weights. Run a short smoke test, inspect predictions, then train a proper baseline. Save configuration and package versions.

## Stage 5 — Controlled experiments
Change one factor at a time: model size, image size, augmentation, optimizer, learning rate, batch size. Keep data splits and evaluation protocol fixed.

## Stage 6 — Deployment
Export to the target runtime, verify numerical agreement, benchmark latency and throughput, and test on target hardware.

## Research reporting template
1. Research question and dataset provenance
2. Split strategy and leakage controls
3. Model/checkpoint and initialization
4. Training configuration and seeds
5. Metrics and uncertainty
6. Error analysis and qualitative examples
7. Runtime, memory, and hardware
8. Limitations, ethics, and reproducibility
