"""Basic YOLO pose-label validation."""
from pathlib import Path

def validate_pose_labels(label_dir, keypoint_count):
    errors=[];rows=0;expected=5+3*keypoint_count
    for p in Path(label_dir).rglob("*.txt"):
        for n,line in enumerate(p.read_text().splitlines(),1):
            if not line.strip(): continue
            rows+=1;v=line.split()
            if len(v)!=expected: errors.append(f"{p}:{n}: expected {expected} values, got {len(v)}");continue
            try:
                vals=list(map(float,v));coords=vals[1:]
                if any(x<0 or x>1 for x in coords): errors.append(f"{p}:{n}: keypoint values must be normalized")
                for j in range(keypoint_count):
                    vis=coords[j*3+2]
                    if vis not in (0,1,2): errors.append(f"{p}:{n}: visibility must be 0, 1, or 2")
            except ValueError: errors.append(f"{p}:{n}: non-numeric value")
    return {"rows":rows,"errors":errors,"valid":not errors}
