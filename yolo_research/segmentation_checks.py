"""Validate YOLO polygon segmentation labels."""
from pathlib import Path

def validate_polygon_labels(label_dir, min_points=3):
    errors=[];files=0;polygons=0
    for p in Path(label_dir).rglob("*.txt"):
        files+=1
        for n,line in enumerate(p.read_text().splitlines(),1):
            if not line.strip(): continue
            v=line.split()
            try:
                cls=int(float(v[0]));coords=list(map(float,v[1:]))
                if len(coords)<2*min_points or len(coords)%2: raise ValueError("polygon needs >=3 x,y points")
                if any(x<0 or x>1 for x in coords): raise ValueError("coordinates must be normalized to [0,1]")
                polygons+=1
            except Exception as e: errors.append(f"{p}:{n}: {e}")
    return {"files":files,"polygons":polygons,"errors":errors,"valid":not errors}
