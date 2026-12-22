"""Convert COCO detection JSON annotations to YOLO normalized labels."""
import json
from pathlib import Path

def coco_to_yolo(annotation_json, output_dir, category_map=None):
    data=json.loads(Path(annotation_json).read_text());out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    cats=sorted(c["id"] for c in data.get("categories",[]));mapping=category_map or {cid:i for i,cid in enumerate(cats)}
    images={i["id"]:i for i in data.get("images",[])};lines={i:[] for i in images}
    for ann in data.get("annotations",[]):
        if ann.get("iscrowd",0): continue
        img=images.get(ann["image_id"])
        if not img: continue
        x,y,w,h=map(float,ann["bbox"]);W=float(img["width"]);H=float(img["height"])
        if W<=0 or H<=0 or w<=0 or h<=0: continue
        cx=(x+w/2)/W;cy=(y+h/2)/H
        if not(0<=cx<=1 and 0<=cy<=1 and 0<w/W<=1 and 0<h/H<=1): continue
        lines[img["id"]].append(f"{mapping[ann['category_id']]} {cx:.8f} {cy:.8f} {w/W:.8f} {h/H:.8f}")
    for image_id,rows in lines.items(): (out/(Path(images[image_id]["file_name"]).stem+".txt")).write_text("\n".join(rows)+("\n" if rows else ""))
    return mapping
