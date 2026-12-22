"""Leakage-safe group splitting (patient/video/site grouping)."""
from sklearn.model_selection import GroupShuffleSplit
import numpy as np

def group_split(groups, test_size=.2, val_size=.1, random_state=42):
    groups=np.asarray(groups)
    if len(groups)==0: raise ValueError("groups cannot be empty")
    idx=np.arange(len(groups))
    first=GroupShuffleSplit(n_splits=1,test_size=test_size,random_state=random_state)
    trainval,test=next(first.split(idx,groups=groups))
    rel_val=val_size/(1-test_size)
    second=GroupShuffleSplit(n_splits=1,test_size=rel_val,random_state=random_state+1)
    train_rel,val_rel=next(second.split(trainval,groups=groups[trainval]))
    train=trainval[train_rel];val=trainval[val_rel]
    assert not(set(groups[train])&set(groups[val]) or set(groups[train])&set(groups[test]) or set(groups[val])&set(groups[test]))
    return train.tolist(),val.tolist(),test.tolist()
