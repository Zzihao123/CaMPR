import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,roc_auc_score,confusion_matrix
from encoders import encoder
from runtime import ROOT,OUT,save_json
class Branch(nn.Module):

    def __init__(self, channels, dim):
        super().__init__()
        self.dim = dim
        self.encoder = encoder(channels, dim)
        self.depth = nn.Sequential(nn.Conv1d(dim, dim, 5, padding=2, groups=dim), nn.SiLU(), nn.Conv1d(dim, dim, 1))
        self.loc = nn.Linear(dim, 1)

    def forward(self, x, valid):
        b, s, c, d, h, w = x.shape
        ok = valid[:, None, :].expand(b, s, d).reshape(-1)
        flat = x.permute(0, 1, 3, 2, 4, 5).reshape(-1, c, h, w)
        encoded = self.encoder(flat[ok]).flatten(1)
        full = encoded.new_zeros((b * s * d, self.dim))
        full[ok] = encoded
        t = full.reshape(b * s, d, self.dim)
        z = t.transpose(1, 2)
        t = (z + self.depth(z)).transpose(1, 2).reshape(b, s, d, self.dim)
        scores = self.loc(t).squeeze(-1).masked_fill(~valid[:, None, :], -10000.0)
        return (t * torch.softmax(scores, 2)[..., None]).sum(2)

def metrics(rows, task):
    y = np.array([r['label'] for r in rows])
    p = np.array([r['probabilities'] for r in rows])
    pred = p.argmax(1)
    result = dict(accuracy=float(accuracy_score(y, pred)), balanced_accuracy=float(balanced_accuracy_score(y, pred)), f1=float(f1_score(y, pred, average='binary' if task == 'cancer' else 'macro')), confusion_matrix=confusion_matrix(y, pred, labels=list(range(p.shape[1]))).tolist())
    result['auc' if task == 'cancer' else 'macro_ovr_auc'] = float(roc_auc_score(y, p[:, 1] if task == 'cancer' else p, multi_class='ovr', average='macro'))
    if task == 'mp':
        result['ordinal_mae'] = float(np.abs(pred - y).mean())
    return result

def privileged_train(train_ids, train_labels, fold, work):
    import mp_privileged_text_alignment_cv as reference
    config = json.loads((OUT / 'mp_reference_config.json').read_text())
    frame = reference.load_clinical(Path(config['clinical_workbook']))
    if not frame.index.is_unique:
        raise ValueError('Duplicated clinical examination IDs')
    selected = [i for i in train_ids if i in frame.index]
    frame = frame.loc[selected]
    values, audit = reference.prepare_privileged(frame, selected, train_labels, 42 + fold, 128)
    audit.update(fit_ids=selected, test_text_used=False, validation_text_used=False, reference_variant='sce_kd_aux')
    save_json(work / f'text_audit_fold{fold}.json', audit)
    with (work / f'privileged_targets_fold{fold}.npz').open('wb') as f:
        np.savez_compressed(f, ids=np.array(selected), **{k: np.stack([values[i][k] for i in selected]) for k in ('text', 'has_text', 'teacher', 'aux', 'aux_mask')})
    return values
