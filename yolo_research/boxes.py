"""Vectorized xyxy box geometry."""
import numpy as np

def box_iou(box, boxes):
    a=np.asarray(box,float).reshape(1,4);b=np.asarray(boxes,float).reshape(-1,4)
    if not len(b): return np.array([])
    lt=np.maximum(a[:,:2],b[:,:2]);rb=np.minimum(a[:,2:],b[:,2:])
    wh=np.maximum(0,rb-lt);inter=wh[:,0]*wh[:,1]
    area_a=np.maximum(0,a[:,2]-a[:,0])*np.maximum(0,a[:,3]-a[:,1])
    area_b=np.maximum(0,b[:,2]-b[:,0])*np.maximum(0,b[:,3]-b[:,1])
    return inter/np.maximum(area_a+area_b-inter,1e-12)
