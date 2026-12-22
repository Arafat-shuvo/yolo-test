"""Stable JSON/CSV export for Ultralytics prediction results."""
import json,csv
from pathlib import Path

def results_to_records(results):
    records=[]
    for result in results:
        boxes=getattr(result,"boxes",None)
        if boxes is None: continue
        xyxy=boxes.xyxy.cpu().tolist();conf=boxes.conf.cpu().tolist();cls=boxes.cls.int().cpu().tolist()
        for coords,score,cid in zip(xyxy,conf,cls):
            records.append({"image":str(result.path),"class_id":int(cid),"class_name":result.names[int(cid)],
                            "confidence":float(score),"x1":coords[0],"y1":coords[1],"x2":coords[2],"y2":coords[3]})
    return records

def write_json(records,path): Path(path).write_text(json.dumps(records,indent=2))
def write_csv(records,path):
    fields=["image","class_id","class_name","confidence","x1","y1","x2","y2"]
    with Path(path).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
