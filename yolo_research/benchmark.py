"""Measure exported model latency and file size; run on target hardware."""
from pathlib import Path
import time,statistics

def benchmark_callable(predict, warmup=5, runs=30):
    if runs<1: raise ValueError("runs must be >= 1")
    for _ in range(warmup): predict()
    samples=[]
    for _ in range(runs):
        start=time.perf_counter();predict();samples.append((time.perf_counter()-start)*1000)
    return {"runs":runs,"latency_ms_mean":statistics.mean(samples),"latency_ms_median":statistics.median(samples),
            "latency_ms_p95":sorted(samples)[min(len(samples)-1,int(.95*len(samples)))],
            "throughput_fps":1000/statistics.mean(samples)}

def model_size_mb(path): return Path(path).stat().st_size/(1024**2)
