"""Helpers for visualizing Ultralytics oriented bounding boxes."""
import numpy as np

def corners_to_polygon(corners):
    a=np.asarray(corners,float)
    if a.shape!=(4,2): raise ValueError("corners must have shape (4,2)")
    return [(int(round(x)),int(round(y))) for x,y in a]

def draw_obb(image, corners, color=(0,255,0), thickness=2):
    import cv2
    pts=np.asarray(corners_to_polygon(corners),dtype=np.int32).reshape((-1,1,2))
    return cv2.polylines(image.copy(),[pts],True,color,thickness)
