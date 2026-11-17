import torch
from runtime import ROOT
def collate(batch):
    arrays = {}
    valid = {}
    present = batch[0][0]
    if any((set(row[0]) != set(present) for row in batch)):
        raise ValueError('Inconsistent sequence keys in batch')
    for seq in (s for s in ('DCE', 'DWI', 'T1', 'T2') if s in present):
        depth = max((row[0][seq].shape[2] for row in batch))
        channels = batch[0][0][seq].shape[1]
        arrays[seq] = torch.zeros((len(batch), 2, channels, depth, 192, 192))
        valid[seq] = torch.zeros((len(batch), depth), dtype=torch.bool)
        for i, (values, labels, eid) in enumerate(batch):
            x = values[seq]
            d, h, w = x.shape[2:]
            y, z = ((192 - h) // 2, (192 - w) // 2)
            if min(y, z) < 0:
                raise ValueError('FOV overflow, never silently crop')
            arrays[seq][i, :, :, :d, y:y + h, z:z + w] = x
            valid[seq][i, :d] = True
    return (arrays, torch.stack([r[1] for r in batch]), valid, [r[2] for r in batch])
