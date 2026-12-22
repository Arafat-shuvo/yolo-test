# Datasets

Do not commit large datasets or trained weights to this repository. Keep data locally or use an approved storage provider.

Recommended layout:
```text
datasets/my_dataset/
  data.yaml
  images/{train,val,test}/
  labels/{train,val,test}/
```

Create a dataset card with source URL, license, collection method, annotation guide, class counts, split strategy, and known limitations. Never publish private, identifiable, or restricted data without authorization.

Use `python scripts/validate_dataset.py --data datasets/my_dataset/data.yaml` for basic structural checks.