"""Detection confidence calibration utilities; matches predictions to GT by IoU."""
import numpy as np

def expected_calibration_error(confidence, correct, bins: int = 10) -> float:
    c=np.asarray(confidence,dtype=float); y=np.asarray(correct,dtype=float)
    if c.shape != y.shape or c.ndim != 1: raise ValueError("confidence and correct must be equal-length vectors")
    if not len(c): raise ValueError("At least one sample is required")
    if np.any((c<0)|(c>1)) or np.any((y<0)|(y>1)): raise ValueError("Values must be in [0,1]")
    edges=np.linspace(0,1,bins+1); ece=0.0
    for lo,hi in zip(edges[:-1],edges[1:]):
        mask=(c>=lo)&((c<hi) if hi<1 else (c<=hi))
        if mask.any(): ece += mask.mean()*abs(c[mask].mean()-y[mask].mean())
    return float(ece)

def reliability_bins(confidence, correct, bins: int=10):
    c=np.asarray(confidence,float);y=np.asarray(correct,float);edges=np.linspace(0,1,bins+1);out=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        m=(c>=lo)&((c<hi) if hi<1 else (c<=hi))
        if m.any(): out.append({"lower":lo,"upper":hi,"count":int(m.sum()),"mean_confidence":float(c[m].mean()),"accuracy":float(y[m].mean())})
    return out
