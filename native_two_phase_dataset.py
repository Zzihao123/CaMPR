import json,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
import native_multiseq_dataset as base
from native_float32_cache import cached,source
ROOT=base.ROOT
MANIFEST_ROOT=ROOT/'data/mp'
collate=base.collate
class TwoPhaseMPDataset(Dataset):

    def __init__(self, ids, manifest_root=MANIFEST_ROOT, task='mp', sequences=None):
        if task not in ('mp', 'cancer'):
            raise ValueError(task)
        self.task = task
        self.memory_cache = {}
        self.sequences = tuple(sequences or ('DCE', 'DWI', 'T1', 'T2'))
        unknown = set(self.sequences) - {'DCE', 'DWI', 'T1', 'T2'}
        if unknown:
            raise ValueError(f'Unknown sequences: {sorted(unknown)}')
        self.root = Path(manifest_root)
        wanted = set(ids)
        self.rows = [r for r in json.loads((self.root / 'manifest.json').read_text()) if r['exam_id'] in wanted]
        if {r['exam_id'] for r in self.rows} != wanted:
            raise ValueError('Unknown or pending examination')
        if any((r['hold_reasons'] for r in self.rows)):
            raise ValueError('Unresolved image QC')

    def __len__(self):
        return len(self.rows)

    def preload(self, budget_bytes):
        used = 0
        for i in range(len(self)):
            item = TwoPhaseMPDataset.__getitem__(self, i)
            size = sum((t.numel() * t.element_size() for t in item[0].values()))
            if used + size > budget_bytes:
                raise MemoryError('Preload exceeds configured memory budget')
            self.memory_cache[i] = item
            used += size
            if i % 50 == 0:
                print(json.dumps(dict(event='preload', samples=i + 1, total=len(self), bytes=used)), flush=True)
        return used

    def __getitem__(self, index):
        if index in self.memory_cache:
            return self.memory_cache[index]
        r = self.rows[index]
        eid = r['exam_id']
        x = {}
        for seq in (s for s in ('DWI', 'T1', 'T2') if s in self.sequences):
            cache = Path(r.get('auxiliary_cache_root', str(self.root / 'cache')))
            path = source(r, self.root, seq)
            ready = cached(path, seq)
            if ready is not None:
                x[seq] = torch.from_numpy(ready)
                continue
            print(json.dumps(dict(event='read_begin', exam=eid, sequence=seq, path=str(path))), flush=True)
            t = time.monotonic()
            a = np.load(path, allow_pickle=False)
            read = time.monotonic() - t
            print(json.dumps(dict(event='convert_begin', exam=eid, sequence=seq, read_seconds=read)), flush=True)
            t = time.monotonic()
            a = a.astype(np.float32)
            convert = time.monotonic() - t
            x[seq] = torch.from_numpy(a)
            print(json.dumps(dict(event='read_convert_done', exam=eid, sequence=seq, read_seconds=read, convert_seconds=convert)), flush=True)
        if 'DCE' in self.sequences:
            path = r.get('two_phase_cache', str(ROOT / 'experiments/native_dce_cv/cache' / f'{eid}.npy'))
            ready = cached(Path(path), 'DCE')
            if ready is not None:
                x['DCE'] = torch.from_numpy(ready)
                label = r['mp_label'] if self.task == 'mp' else [r['left_label'], r['right_label']]
                return (x, torch.tensor(label, dtype=torch.long), eid)
            raw = np.load(path, mmap_mode='r')
            pre = np.asarray(raw[:, 0], dtype=np.float32)
            post = np.asarray(raw[:, 1], dtype=np.float32)
            mask = np.asarray(raw[:, -1] > 0.5, dtype=np.float32)
            inside = pre[mask > 0.5]
            if not inside.size:
                raise ValueError('Empty DCE mask')
            mean = float(inside.mean())
            std = max(float(inside.std()), 1e-06)
            channels = np.stack([(pre - mean) / std, (post - mean) / std, (post - pre) / std, mask], axis=1)
            channels[:, :3] *= mask[:, None]
            if not np.isfinite(channels).all():
                raise ValueError('Invalid two-phase input')
            x['DCE'] = torch.from_numpy(channels)
        label = r['mp_label'] if self.task == 'mp' else [r['left_label'], r['right_label']]
        return (x, torch.tensor(label, dtype=torch.long), eid)
