# YOLO Learning & Research Lab

A practical, code-first repository for learning, training, evaluating, and deploying **You Only Look Once (YOLO)** models.

> The examples use the Ultralytics Python API. Model names and supported tasks evolve; check the official documentation before choosing a checkpoint. The current docs highlight YOLO26 for new projects and retain YOLO11/YOLOv8 for existing workflows.

## What is included

| Module | Coverage |
|---|---|
| 01 Fundamentals | YOLO concepts, bounding boxes, IoU, NMS, precision/recall, mAP |
| 02 Dataset | YOLO labels, YAML configuration, validation, dataset statistics |
| 03 Detection | CLI/Python inference, custom training, validation, error analysis |
| 04 Segmentation | Instance segmentation training and mask inference |
| 05 Tracking | Video/webcam tracking and object counting |
| 06 Experiments | Reproducible runs, model-size comparison, Optuna tuning |
| 07 Evaluation | Confusion matrix, per-class metrics, speed benchmarking |
| 08 Deployment | ONNX export, inference wrapper, FastAPI example |
| 09 Projects | End-to-end traffic detection, PPE detection, aerial object detection templates |

## Quick start

Python 3.10–3.12 is a practical environment choice for broad package compatibility. Install a PyTorch build suitable for your CPU/CUDA setup first, then:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
yolo checks
```

Run a pretrained detection model (downloads weights on first use):

```bash
yolo predict model=yolo26n.pt source=assets/sample.jpg imgsz=640
```

Or use Python:

```python
from ultralytics import YOLO
model = YOLO("yolo26n.pt")
results = model.predict(source="assets/sample.jpg", imgsz=640, conf=0.25, save=True)
```

## Custom dataset layout

```text
datasets/my_dataset/
├── data.yaml
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Each image has a same-stem .txt label file. Detection rows use normalized values:

```text
class_id x_center y_center width height
```

Coordinates and dimensions are normalized to [0, 1]. See [dataset guide](docs/DATASET_GUIDE.md).

## Train your detector

```bash
python scripts/train_detector.py --model yolo26n.pt --data datasets/my_dataset/data.yaml --epochs 100 --imgsz 640
```

For a short smoke test, use `--epochs 3`. Do not use the smoke-test run as a scientific result.

## Reproducible research checklist

- Keep train/validation/test splits separate; avoid near-duplicate leakage.
- Split by subject, video, camera, site, or acquisition session when correlated images exist.
- Report class-wise precision, recall, AP, mAP50 and mAP50-95.
- Report image size, confidence/IoU thresholds, hardware, package versions, and inference batch size.
- Compare speed and accuracy on the same hardware and preprocessing pipeline.
- Run multiple seeds where feasible and report mean ± standard deviation.
- Inspect false positives and false negatives; do not rely on a single aggregate metric.
- Keep the test set untouched until model selection is complete.

## Repository map

See [docs/ROADMAP.md](docs/ROADMAP.md) for the learning path, [docs/METRICS.md](docs/METRICS.md) for evaluation, and [projects/](projects/) for project blueprints.

## Important notes

- These scripts are educational templates. Dataset paths, class names, and hardware settings must be adapted.
- Training and export scripts have not been executed against your local datasets or GPU.
- Ultralytics licensing can affect research and commercial use. Review the current [license terms](https://docs.ultralytics.com/) before deployment.
- Never deploy a detector for safety-critical decisions without domain-specific validation and human oversight.

## Official references

- [Ultralytics documentation](https://docs.ultralytics.com/)
- [Quickstart](https://docs.ultralytics.com/quickstart/)
- [Python usage](https://docs.ultralytics.com/usage/python/)
- [Configuration reference](https://docs.ultralytics.com/usage/cfg/)
- [Model task support](https://docs.ultralytics.com/models/)
- [YOLO label format and dataset guidance](https://docs.ultralytics.com/datasets/detect/)

## Suggested learning order

1. Read the fundamentals and metric notes.
2. Prepare and validate a small dataset.
3. Run pretrained inference and inspect predictions.
4. Fine-tune a nano model; establish a baseline.
5. Compare model sizes and image resolutions.
6. Add tracking or segmentation only when the task requires it.
7. Export, benchmark, and document limitations.
