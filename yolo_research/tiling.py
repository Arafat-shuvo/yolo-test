"""Overlapping image tiling for high-resolution YOLO inference."""
from __future__ import annotations
from pathlib import Path
import numpy as np

def generate_tiles(image, tile_size=1024, overlap=.2):
    """Yield (x_offset, y_offset, tile_array); covers right/bottom borders."""
    arr=np.asarray(image)
    if arr.ndim not in (2,3): raise ValueError("image must be HxW or HxWxC")
    h,w=arr.shape[:2]
    if tile_size<1 or not 0<=overlap<1: raise ValueError("invalid tile_size or overlap")
    stride=max(1,int(tile_size*(1-overlap)))
    xs=list(range(0,max(w-tile_size,0)+1,stride));ys=list(range(0,max(h-tile_size,0)+1,stride))
    if not xs or xs[-1]+tile_size<w: xs.append(max(0,w-tile_size))
    if not ys or ys[-1]+tile_size<h: ys.append(max(0,h-tile_size))
    for y in sorted(set(ys)):
        for x in sorted(set(xs)):
            yield x,y,arr[y:min(y+tile_size,h),x:min(x+tile_size,w)]

def tiled_predict(model, image, tile_size=1024, overlap=.2, conf=.25, iou=.5):
    """Run model per tile; return global xyxy boxes, scores, classes.

    Performs class-agnostic NMS across tile outputs to remove overlap duplicates.
    """
    import torch
    from torchvision.ops import nms
    all_boxes=[];all_scores=[];all_classes=[]
    for x,y,tile in generate_tiles(image,tile_size,overlap):
        result=model.predict(tile,conf=conf,verbose=False)[0]
        if result.boxes is None or len(result.boxes)==0: continue
        b=result.boxes.xyxy.detach().cpu().clone()
        b[:,[0,2]]+=x;b[:,[1,3]]+=y
        all_boxes.append(b);all_scores.append(result.boxes.conf.detach().cpu());all_classes.append(result.boxes.cls.detach().cpu())
    if not all_boxes: return {"boxes":torch.empty((0,4)),"scores":torch.empty(0),"classes":torch.empty(0,dtype=torch.long)}
    boxes=torch.cat(all_boxes);scores=torch.cat(all_scores);classes=torch.cat(all_classes).long()
    # NMS per class avoids suppressing overlapping objects of different categories.
    keep=[]
    for cls in classes.unique():
        idx=torch.where(classes==cls)[0]
        keep.extend(idx[nms(boxes[idx],scores[idx],iou)].tolist())
    keep=torch.tensor(sorted(keep,key=lambda i:float(scores[i]),reverse=True),dtype=torch.long)
    return {"boxes":boxes[keep],"scores":scores[keep],"classes":classes[keep]}
