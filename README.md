# YOLO Research & Engineering Lab

A practical learning and experimentation repository for Ultralytics YOLO workflows: detection, segmentation, tracking, dataset QA, evaluation, export, and deployment.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[vision,test]"
pytest -q
```

For optional tools: `pip install -e ".[augmentation,demo,api]"`.

## Existing learning workflow
- `01_fundamentals/`: box geometry fundamentals.
- `scripts/`: training, prediction, validation, tracking, segmentation, export.
- `experiments/`: Optuna tuning template.
- `projects/`: traffic analytics and PPE project blueprints.

## Research utilities (new)
- `yolo_research/augment.py`: optional Albumentations pipeline.
- `class_balance.py`: class/instance frequency reports.
- `threshold_sweep.py`: validation confidence/IoU sweeps.
- `calibration.py`: ECE and reliability bins for matched detections.
- `error_analysis.py`, `boxes.py`: simple IoU-based error summaries.
- `group_split.py`: patient/video/group-aware train-validation-test splits.
- `manifest.py`: experiment and dataset provenance.
- `inference_export.py`: structured JSON/CSV prediction exports.
- `active_learning.py`: uncertainty-based sample ranking.
- `convert_coco.py`: COCO bbox to YOLO label conversion.
- `segmentation_checks.py`, `pose_checks.py`: basic task-label validation.
- `obb.py`: oriented box drawing helpers.
- `benchmark.py`, `video_metrics.py`: latency/model-size and video throughput measurement.

## Deployment and CI
- `deployment/secure_api.py`: bounded image upload FastAPI service.
- `demo/app.py`: optional local Streamlit demo.
- `.github/workflows/ci.yml`: automated unit tests.

See [Advanced Experiments](docs/ADVANCED_EXPERIMENTS.md) for usage, assumptions, and limitations.

## Important research notes
1. Split by patient/video/site when correlated samples exist. Keep the test set frozen.
2. Tune thresholds and calibrate scores on validation data only.
3. Report per-class AP, precision, recall, calibration, latency, and hardware.
4. The included matchers and validators are lightweight helpers, not replacements for official COCO/track evaluation.
5. No model training, benchmark, or GPU inference is claimed to have been run by adding these source files. Run the workflows on your dataset and hardware and record the results.
