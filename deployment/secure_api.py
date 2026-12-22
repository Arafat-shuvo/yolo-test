"""Safer optional FastAPI inference service with upload limits."""
from __future__ import annotations
import io,os
from fastapi import FastAPI,UploadFile,File,HTTPException
from PIL import Image,UnidentifiedImageError
from ultralytics import YOLO

MAX_BYTES=int(os.getenv("YOLO_MAX_UPLOAD_BYTES",10*1024*1024))
MAX_PIXELS=int(os.getenv("YOLO_MAX_PIXELS",25_000_000))
MODEL_PATH=os.getenv("YOLO_MODEL","yolo26n.pt")
app=FastAPI(title="YOLO inference API",version="1.0.0")
model=None

@app.on_event("startup")
def load_model():
    global model
    model=YOLO(MODEL_PATH)

@app.post("/predict")
async def predict(file: UploadFile=File(...)):
    if file.content_type not in {"image/jpeg","image/png","image/webp"}:
        raise HTTPException(415,"Only JPEG, PNG, and WebP images are accepted")
    raw=await file.read(MAX_BYTES+1)
    if len(raw)>MAX_BYTES: raise HTTPException(413,"Upload exceeds configured size limit")
    try:
        image=Image.open(io.BytesIO(raw));image.verify()
        image=Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError,OSError): raise HTTPException(400,"Invalid image")
    if image.width*image.height>MAX_PIXELS: raise HTTPException(413,"Image dimensions exceed pixel limit")
    if model is None: raise HTTPException(503,"Model is not loaded")
    result=model.predict(image,verbose=False)[0]
    boxes=[]
    if result.boxes is not None:
        for b in result.boxes:
            cid=int(b.cls.item())
            boxes.append({"class_id":cid,"class_name":result.names[cid],"confidence":float(b.conf.item()),
                          "xyxy":[float(v) for v in b.xyxy[0].tolist()]})
    return {"width":image.width,"height":image.height,"detections":boxes}
