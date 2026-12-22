"""Minimal FastAPI inference endpoint.
Run: uvicorn deployment.api:app --reload
Set YOLO_WEIGHTS to a trained checkpoint for custom inference.
"""
import os
import tempfile
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from deployment.predictor import Detector

WEIGHTS = os.getenv("YOLO_WEIGHTS", "yolo26n.pt")
detector = Detector(WEIGHTS, os.getenv("YOLO_DEVICE"))
app = FastAPI(title="YOLO Inference API", version="1.0.0")

@app.get("/health")
def health():
    return {"status": "ok", "weights": WEIGHTS}

@app.post("/predict")
async def predict(file: UploadFile = File(...), conf: float = 0.25):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload an image file")
    suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(await file.read())
            temp_path = tmp.name
        return {"results": detector.predict(temp_path, conf=conf)}
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
