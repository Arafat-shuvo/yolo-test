"""Reusable inference wrapper with explicit thresholds."""
from ultralytics import YOLO

class Detector:
    def __init__(self, weights: str, device: str | None = None):
        self.model = YOLO(weights)
        self.device = device

    def predict(self, source, conf: float = 0.25, imgsz: int = 640):
        results = self.model.predict(source=source, conf=conf, imgsz=imgsz,
                                     device=self.device, verbose=False)
        output = []
        for result in results:
            detections = []
            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls[0].cpu())
                    detections.append({
                        "xyxy": box.xyxy[0].cpu().tolist(),
                        "confidence": float(box.conf[0].cpu()),
                        "class_id": class_id,
                        "class_name": result.names[class_id],
                    })
            output.append({"source": str(result.path), "detections": detections})
        return output
