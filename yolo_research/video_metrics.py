"""Tracking/video throughput metrics; GT identity metrics require external annotations."""
import time

def benchmark_stream(model, source, max_frames=300, **kwargs):
    start=time.perf_counter();frames=0;detections=0
    for result in model.track(source=source,stream=True,**kwargs):
        frames+=1
        boxes=getattr(result,"boxes",None)
        detections += len(boxes) if boxes is not None else 0
        if frames>=max_frames: break
    elapsed=time.perf_counter()-start
    return {"frames":frames,"detections":detections,"elapsed_seconds":elapsed,
            "fps":frames/elapsed if elapsed else 0.0,"note":"No identity metric computed without ground-truth tracks."}
