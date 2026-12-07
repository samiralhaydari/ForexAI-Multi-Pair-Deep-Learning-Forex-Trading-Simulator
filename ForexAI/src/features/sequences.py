from __future__ import annotations
import numpy as np

def common_index(feature_frames: dict, pairs: list[str]):
    idx=None
    for pair in pairs:
        if pair not in feature_frames:
            raise ValueError(f"Required model pair {pair} is missing from the dataset.")
        current=feature_frames[pair].index
        idx=current if idx is None else idx.intersection(current)
    return idx.sort_values()

def latest_sequence(feature_frames: dict, pairs: list[str], feature_names: list[str], sequence_length: int):
    idx=common_index(feature_frames,pairs)
    if len(idx)<sequence_length:
        raise ValueError(f"At least {sequence_length} aligned H1 candles are required; found {len(idx)}.")
    end=idx[-1]; start_pos=len(idx)-sequence_length; window=idx[start_pos:]
    arrays=[]
    for pair in pairs:
        arrays.append(feature_frames[pair].reindex(window)[feature_names].to_numpy(dtype=np.float32))
    return np.stack(arrays,axis=0), end

def iter_sequence_batches(feature_frames: dict, pairs: list[str], feature_names: list[str], sequence_length: int, batch_size: int=64, max_samples: int | None=None):
    idx=common_index(feature_frames,pairs)
    if len(idx)<sequence_length:
        raise ValueError(f"At least {sequence_length} aligned H1 candles are required; found {len(idx)}.")
    arrays=[feature_frames[p].reindex(idx)[feature_names].to_numpy(dtype=np.float32) for p in pairs]
    end=len(idx)
    start=max(sequence_length-1,end-max_samples) if max_samples else sequence_length-1
    batch=[]; times=[]
    for i in range(start,end):
        batch.append(np.stack([a[i-sequence_length+1:i+1] for a in arrays],axis=0))
        times.append(idx[i])
        if len(batch)>=batch_size:
            yield np.stack(batch,axis=0), times
            batch=[]; times=[]
    if batch:
        yield np.stack(batch,axis=0), times
