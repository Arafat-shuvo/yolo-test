"""Confidence/IoU sweep wrapper around Ultralytics validation."""
from pathlib import Path
import csv

def sweep(model, data: str, conf_values=(0.001,0.01,0.05,0.1,0.25), iou_values=(0.5,0.6,0.7), **kwargs):
    rows=[]
    for conf in conf_values:
        for iou in iou_values:
            metrics=model.val(data=data, conf=float(conf), iou=float(iou), plots=False, **kwargs)
            box=metrics.box
            rows.append({"conf":conf,"iou":iou,"precision":float(box.mp),"recall":float(box.mr),
                         "map50":float(box.map50),"map50_95":float(box.map)})
    return rows

def save_csv(rows, path):
    if not rows: raise ValueError("No sweep results")
    with Path(path).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
