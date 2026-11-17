import hashlib,json
from pathlib import Path
import numpy as np
from runtime import ROOT
OUT=ROOT/'outputs/tensor_cache'
def source(row,root,seq):
    if seq=='DCE': return Path(row['two_phase_cache'])
    return Path(row.get('auxiliary_cache_root',str(root/'cache')))/row['exam_id']/f'{seq}.npy'
def identity(path, seq):
    path = path.resolve()
    s = path.stat()
    info = dict(path=str(path), size=s.st_size, mtime_ns=s.st_mtime_ns, sequence=seq, recipe='two-phase-f32-v1')
    key = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    return (key, info)

def destination(path, seq):
    key, info = identity(path, seq)
    return (OUT / 'arrays' / f'{key}.npy', info)

def convert(path, seq):
    import time

    def stage(name):
        print(json.dumps(dict(event='conversion_stage', path=str(path), sequence=seq, stage=name, time=time.time())), flush=True)
    stage('read')
    raw = np.load(path, allow_pickle=False)
    stage('float32_conversion')
    if seq != 'DCE':
        result = raw.astype(np.float32)
        stage('converted')
        return result
    pre = np.asarray(raw[:, 0], dtype=np.float32)
    post = np.asarray(raw[:, 1], dtype=np.float32)
    stage('mask')
    mask = np.asarray(raw[:, -1] > 0.5, dtype=np.float32)
    inside = pre[mask > 0.5]
    if not inside.size:
        raise ValueError('Empty DCE mask')
    stage('statistics')
    mean = float(inside.mean())
    std = max(float(inside.std()), 1e-06)
    stage('normalize_and_difference')
    channels = np.stack([(pre - mean) / std, (post - mean) / std, (post - pre) / std, mask], axis=1)
    channels[:, :3] *= mask[:, None]
    stage('converted')
    return channels

def cached(path, seq):
    dest, info = destination(path, seq)
    meta = dest.with_suffix('.json')
    if not meta.exists():
        return None
    record = json.loads(meta.read_text())
    if record['source'] != info:
        return None
    a = np.load(dest, allow_pickle=False)
    if a.dtype != np.float32 or list(a.shape) != record['shape']:
        raise ValueError('Invalid persistent cache ' + str(dest))
    return a
