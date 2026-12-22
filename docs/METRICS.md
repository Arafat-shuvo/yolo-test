# Object Detection Metrics

## Intersection over Union (IoU)
For predicted box P and ground-truth box G:

`IoU = area(P intersection G) / area(P union G)`

A prediction is matched according to the evaluation protocol and IoU threshold. Matching rules matter: one ground-truth object must not be counted as multiple true positives.

## Precision and recall
- Precision = TP / (TP + FP): among predicted detections, how many are correct?
- Recall = TP / (TP + FN): among real objects, how many were found?

Increasing confidence threshold often increases precision and decreases recall, but the curve is dataset-dependent.

## AP and mAP
Average Precision (AP) summarizes the precision-recall curve for one class. Mean AP averages AP across classes.
- mAP50: AP at IoU 0.50.
- mAP50-95: average AP across IoU thresholds 0.50 to 0.95 in increments of 0.05.

Always state the metric definition and evaluation settings. A higher mAP does not automatically imply lower latency or better rare-class performance.

## Runtime
Report hardware, software versions, input size, batch size, precision mode, warm-up, and whether preprocessing/postprocessing are included. Measure latency and throughput.
