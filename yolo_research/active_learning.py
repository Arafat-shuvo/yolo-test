"""Unlabeled image triage using prediction uncertainty proxies."""
from pathlib import Path
import numpy as np

def uncertainty_score(result):
    boxes=getattr(result,"boxes",None)
    if boxes is None or len(boxes)==0: return 1.0
    c=boxes.conf.detach().cpu().numpy().clip(1e-8,1-1e-8)
    # Low confidence plus ambiguous binary entropy; score normalized to [0,1].
    entropy=-(c*np.log(c)+(1-c)*np.log(1-c))/np.log(2)
    return float(np.mean(entropy))

def rank_results(results):
    return sorted([{"path":str(r.path),"score":uncertainty_score(r)} for r in results],key=lambda x:x["score"],reverse=True)

def export_selection(ranked,output,top_k=100):
    chosen=ranked[:max(0,top_k)]
    Path(output).write_text("\n".join(x["path"] for x in chosen)+("\n" if chosen else ""))
    return chosen
