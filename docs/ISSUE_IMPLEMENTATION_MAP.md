# Implementation map for Issues #29–#48

| Issue | Implementation |
|---|---|
| #29 Augmentation | `yolo_research/augment.py` |
| #30 Class imbalance | `yolo_research/class_balance.py` |
| #31 Threshold sweep | `yolo_research/threshold_sweep.py` |
| #32 Calibration | `yolo_research/calibration.py` |
| #33 Error analysis | `yolo_research/error_analysis.py`, `boxes.py` |
| #34 Small objects / tiling | Advanced workflow guidance; tiled inference remains backend-specific |
| #35 Group split | `yolo_research/group_split.py` |
| #36 Provenance | `yolo_research/manifest.py` |
| #37 Multi-GPU / AMP | `docs/ADVANCED_EXPERIMENTS.md` |
| #38 Batch inference export | `yolo_research/inference_export.py` |
| #39 Video throughput | `yolo_research/video_metrics.py` |
| #40 Active learning | `yolo_research/active_learning.py` |
| #41 COCO conversion | `yolo_research/convert_coco.py` |
| #42 Segmentation QA | `yolo_research/segmentation_checks.py` |
| #43 Pose QA | `yolo_research/pose_checks.py` |
| #44 OBB visualization | `yolo_research/obb.py` |
| #45 Compression benchmark | `yolo_research/benchmark.py` + advanced guide |
| #46 API safety | `deployment/secure_api.py` |
| #47 Web demo | `demo/app.py` |
| #48 CI and tests | `.github/workflows/ci.yml`, `tests/` |

Some tasks are implemented as baseline utilities or documented reproducible workflows rather than full production pipelines. In particular, true tracking metrics require labeled identities, compression is backend-dependent, and small-object tiling requires dataset-specific overlap/merge policy.
