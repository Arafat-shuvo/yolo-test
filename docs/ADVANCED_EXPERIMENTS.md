# Advanced YOLO Experiments

## Augmentation
Use `yolo_research.augment.build_albumentations_pipeline` for an Albumentations pipeline with YOLO-format boxes. Validate transformed boxes and inspect visual samples. Ultralytics also has native mosaic/mixup/HSV augmentations; avoid applying two independent pipelines unintentionally.

## Group-aware splitting
Use `group_split(groups)` when records belong to patients, videos, sites, or scenes. Group identifiers must be assigned before splitting. Never randomly split frames from the same video across train and test.

## Calibration and threshold analysis
Run confidence/IoU sweeps on validation data only. ECE requires a well-defined prediction-to-ground-truth matching rule; the helper accepts already matched confidence/correctness pairs. Report bin counts and matching IoU. Do not interpret raw detector confidence as a calibrated disease probability.

## Active learning and error analysis
Uncertainty scores are ranking heuristics, not probabilities. Review selected samples manually and keep a frozen test set. The error helper is a simple one-to-one IoU matcher; for rigorous detection evaluation use COCO-style matching and report class-wise AP.

## Model compression
Export candidate models using `scripts/export_model.py`, then benchmark on the actual deployment device with `yolo_research.benchmark`. Record precision mode, input size, batch size, warm-up, runtime, and hardware. Quantization/pruning support is backend/model dependent; compare accuracy on the same held-out set and never infer speedups from file size alone.

## Multi-GPU and mixed precision
Ultralytics supports device selection such as `device=0,1` in supported training environments; distributed training is commonly launched with its CLI. Use `amp=True` (default in many versions) only after checking logs and numerical stability. Start with one GPU, verify the data pipeline, then scale. Multi-GPU throughput depends on interconnect, batch size, and data loading. Save exact package versions and command lines.

## Video tracking
The stream benchmark reports throughput only. IDF1, HOTA, and MOTA require frame-level identity ground truth and a dedicated evaluator. Do not label FPS as tracking accuracy.

## OBB, segmentation, pose
The validation helpers check basic normalized coordinates and schema shape; they do not replace task-specific dataset validators. OBB polygons need consistent vertex order. Pose visibility follows the selected dataset convention.

## API and demo
`deployment/secure_api.py` is an optional bounded-upload service. Put it behind HTTPS, authentication, rate limiting, and a reverse proxy in production. The Streamlit demo is for local experiments only; do not expose arbitrary weight paths to untrusted users.
