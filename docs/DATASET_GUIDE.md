# Dataset Preparation Guide

## Directory structure
```text
datasets/project/
├── data.yaml
├── images/{train,val,test}/
└── labels/{train,val,test}/
```

## data.yaml example
```yaml
path: /absolute/path/to/datasets/project
train: images/train
val: images/val
test: images/test
names:
  0: person
  1: helmet
  2: vest
```

Use class IDs 0..N-1. Number and order of names must match label IDs.

## Detection label format
One object per line:
```text
class_id x_center y_center width height
```
Coordinates are normalized by image width/height. Values must be between 0 and 1; width and height must be positive.

## Split strategy
For video or medical imagery, random image-level splitting can leak near-identical frames or patient information. Prefer group-wise splitting by patient, video, camera, location, or acquisition session.

## Quality checks
Run `python scripts/validate_dataset.py --data datasets/project/data.yaml`. Review warnings manually; automated checks cannot determine semantic annotation quality.

## Dataset card
Record source, license, collection period, number of images, class counts, annotation instructions, split logic, known biases, and restrictions.
