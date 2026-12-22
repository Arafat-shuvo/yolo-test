"""Class frequency and imbalance reports for YOLO-format labels."""
from collections import Counter
from pathlib import Path
import json

def class_counts(label_dir: str | Path, class_names: dict[int, str] | None = None) -> dict:
    counts, images = Counter(), Counter()
    for path in sorted(Path(label_dir).rglob("*.txt")):
        seen=set()
        for line_no,line in enumerate(path.read_text().splitlines(),1):
            if not line.strip(): continue
            parts=line.split()
            if len(parts)<5: raise ValueError(f"{path}:{line_no}: expected class x y w h")
            cid=int(float(parts[0])); counts[cid]+=1; seen.add(cid)
        images.update(seen)
    total=sum(counts.values())
    return {"instances":dict(counts),"images":dict(images),"total":total,
            "imbalance_ratio":(max(counts.values())/min(counts.values()) if counts else None),
            "names":{k:(class_names or {}).get(k,str(k)) for k in counts}}

def save_report(report: dict, output: str | Path) -> None:
    Path(output).write_text(json.dumps(report,indent=2))
