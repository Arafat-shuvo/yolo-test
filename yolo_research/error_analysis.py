"""Simple box matching and detection error summaries."""
import numpy as np
from .boxes import box_iou

def summarize_errors(pred_boxes, pred_classes, gt_boxes, gt_classes, iou_threshold=.5):
    pb=np.asarray(pred_boxes,float).reshape(-1,4);gb=np.asarray(gt_boxes,float).reshape(-1,4)
    pc=np.asarray(pred_classes,int);gc=np.asarray(gt_classes,int)
    if len(pb)!=len(pc) or len(gb)!=len(gc): raise ValueError("Boxes/classes length mismatch")
    used=set();tp=fp=cls_err=loc_err=0
    for i,p in enumerate(pb):
        overlaps=box_iou(p,gb) if len(gb) else np.array([])
        order=np.argsort(overlaps)[::-1] if len(gb) else []
        match=next((int(j) for j in order if overlaps[j]>=iou_threshold and int(j) not in used),None)
        if match is None: fp+=1
        else:
            used.add(match)
            if pc[i]==gc[match]: tp+=1
            else: cls_err+=1
    fn=len(gb)-len(used)
    return {"true_positive":tp,"false_positive":fp,"false_negative":fn,"classification_mismatch":cls_err,
            "unmatched_ground_truth":fn}
