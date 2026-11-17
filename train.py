"""CaMPR formal training: required encoder pretraining and complete four-sequence model."""
import argparse, copy, json, os, random, sys, time, faulthandler
os.environ['NUMPY_MADVISE_HUGEPAGE'] = '0'
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
import native_cancer_mp_pipeline as base
from native_two_phase_dataset import TwoPhaseMPDataset, collate
from runtime import ROOT, OUT, save_json
CANCER_ROOT = ROOT / 'data/cancer'
MP_ROOT = ROOT / 'data/mp'
CANON = ('DCE', 'DWI', 'T1', 'T2')
DIMS = {'DCE': 96, 'DWI': 48, 'T1': 48, 'T2': 48}
SINGLES = ('dce2', 'dwi', 't1', 't2')

def parse_variant(name):
    if name not in (*SINGLES, 'dce_dwi_t1_t2'):
        raise ValueError('Only required pretraining and complete model are supported')
    return (('DCE',) if name == 'dce2' else tuple((x.upper() for x in name.split('_'))), 'two')

def seed(v):
    random.seed(v)
    np.random.seed(v)
    torch.manual_seed(v)
    torch.cuda.manual_seed_all(v)

def prepare():
    OUT.mkdir(exist_ok=True)
    rows = json.loads((CANCER_ROOT / 'manifest.json').read_text())
    assert len(rows) >= 1100 and (not any((r.get('hold_reasons') for r in rows)))
    ids = np.array([r['exam_id'] for r in rows])
    targets = np.array([r['left_label'] + 2 * r['right_label'] for r in rows])
    parent = {e: e for e in ids.tolist()}
    owner = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for r in rows:
        phases = r.get('two_phase_sources', [])
        assert len(phases) == 2 and phases[0].get('pixel_sha256') != phases[1].get('pixel_sha256')
        for p in phases:
            h = p.get('pixel_sha256')
            assert h
            if h in owner:
                parent[find(r['exam_id'])] = find(owner[h])
            else:
                owner[h] = r['exam_id']
    groups = np.array([find(e) for e in ids])
    buckets = [x for _, x in StratifiedGroupKFold(5, shuffle=True, random_state=20260915).split(ids, targets, groups)]
    folds = []
    for k in range(5):
        parts = {'test': buckets[k], 'val': buckets[(k + 1) % 5], 'train': np.concatenate([buckets[j] for j in range(5) if j not in (k, (k + 1) % 5)])}
        gs = {n: set(groups[ix]) for n, ix in parts.items()}
        assert not (gs['train'] & gs['val'] or gs['train'] & gs['test'] or gs['val'] & gs['test'])
        folds.append({n: ids[ix].tolist() for n, ix in parts.items()})
    mp = json.loads((MP_ROOT / 'manifest.json').read_text())
    assert len(mp) == 591
    mp_ids = {r['exam_id'] for r in mp}
    mp_folds = json.loads((MP_ROOT / 'mp_folds.json').read_text())
    assert {e for f in mp_folds for e in f['test']} == mp_ids
    save_json(OUT / 'cancer_folds.json', folds)
    save_json(OUT / 'mp_folds.json', mp_folds)
    save_json(OUT / 'mp_labels.json', {r['exam_id']: r['mp_label'] for r in mp})
    config = json.loads((ROOT / 'data/mp_reference_config.json').read_text())
    save_json(OUT / 'mp_reference_config.json', config)
    save_json(OUT / 'audit.json', dict(cancer_examinations=len(rows), mp_examinations=len(mp), dce_policy='DCE0 plus verified DCE1-or-later; current ready manifest explicit selected post', cancer_variants=list(SINGLES) + ['dce_dwi_t1_t2'], cancer_fold_sizes=[{k: len(v) for k, v in f.items()} for f in folds], mp_fold_sizes=[{k: len(v) for k, v in f.items()} for f in mp_folds], exact_DCE_content_grouped=True, duplicate_examinations_retained=True, test_inference='MRI only', training_started=False))
    print((OUT / 'audit.json').read_text(), flush=True)

class Samples(TwoPhaseMPDataset):

    def __init__(self, ids, root, task, sequences=None, augment=False):
        super().__init__(ids, root, task, sequences)
        self.augment = augment

    def __getitem__(self, i):
        x, y, e = super().__getitem__(i)
        if self.augment and random.random() < 0.5:
            x = {s: a.flip(-1) for s, a in x.items()}
        return (x, y, e)

class Network(nn.Module):

    def __init__(self, task, variant):
        super().__init__()
        self.task = task
        self.seqs, self.dce_mode = parse_variant(variant)
        channels = {s: 4 if s == 'DCE' else 2 for s in self.seqs}
        self.branches = nn.ModuleDict({s: base.Branch(channels[s], DIMS[s]) for s in self.seqs})
        width = 3 * sum((DIMS[s] for s in self.seqs))
        self.head = nn.Sequential(nn.Linear(width, 192), nn.GELU(), nn.Dropout(0.35), nn.Linear(192, 2 if task == 'cancer' else 3))
        if task == 'mp':
            self.text_projection = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 128))
            self.auxiliary_head = nn.Sequential(nn.Linear(width, 192), nn.GELU(), nn.Dropout(0.2), nn.Linear(192, 14))

    def forward(self, x, valid):
        values = []
        for s in self.seqs:
            a = x[s]
            values.append(self.branches[s](a, valid[s]))
        pooled = torch.cat(values, 2)
        l, r = (pooled[:, 0], pooled[:, 1])
        if self.task == 'cancer':
            return (torch.stack([self.head(torch.cat([l, r, l - r], 1)), self.head(torch.cat([r, l, r - l], 1))], 1), None)
        z = torch.cat([l, r, torch.abs(l - r)], 1)
        return (self.head(z), {'text': self.text_projection(z), 'aux': self.auxiliary_head(z)})

def device(x, valid, seqs):
    return ({s: x[s].cuda(non_blocking=True) for s in seqs}, {s: valid[s].cuda(non_blocking=True) for s in seqs})

def trace_stage(stage, **fields):
    print(json.dumps(dict(event='progress', stage=stage, pid=os.getpid(), time=time.time(), **fields)), flush=True)

def traced_batches(loader, phase):
    iterator = iter(loader)
    for batch in range(1, len(loader) + 1):
        trace_stage('load_begin', phase=phase, batch=batch, batches=len(loader))
        started = time.monotonic()
        item = next(iterator)
        trace_stage('load_end', phase=phase, batch=batch, seconds=time.monotonic() - started)
        yield (batch, item)

@torch.no_grad()
def predict(model, loader, task):
    model.eval()
    out = []
    for batch, (x, y, valid, ids) in traced_batches(loader, 'inference'):
        started = time.monotonic()
        trace_stage('inference_begin', batch=batch)
        x, valid = device(x, valid, model.seqs)
        with torch.amp.autocast('cuda', dtype=torch.float16 if task == 'cancer' else torch.bfloat16):
            z, _ = model(x, valid)
        p = torch.softmax(z.float(), -1).cpu().numpy()
        trace_stage('inference_end', batch=batch, seconds=time.monotonic() - started)
        for i, e in enumerate(ids):
            if task == 'cancer':
                for side, n in enumerate(('left', 'right')):
                    out.append(dict(exam_id=e, side=n, label=int(y[i, side]), probabilities=p[i, side].tolist()))
            else:
                out.append(dict(exam_id=e, label=int(y[i]), probabilities=p[i].tolist()))
    return out

def init_from_singles(model, fold):
    for s in model.seqs:
        variant = 'dce2' if s == 'DCE' else s.lower()
        path = OUT / 'cancer' / variant / f'fold_{fold}_best.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        prefix = f'branches.{s}.'
        own = model.state_dict()
        take = {k: v for k, v in state.items() if k.startswith(prefix) and k in own and (own[k].shape == v.shape)}
        if not take:
            raise ValueError('No encoder transfer ' + s)
        model.load_state_dict(take, strict=False)

def train(task, variant, fold):
    import fcntl
    work = OUT / task / variant
    work.mkdir(parents=True, exist_ok=True)
    save_json(work / f'guidance_fold{fold}.json', dict(text_alignment=True, text_distillation=True, clinical_auxiliary=True, seed=20260915 + fold))
    with (work / f'fold_{fold}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        faulthandler.enable()
        faulthandler.dump_traceback_later(120, repeat=True)
        trace_stage('initialization', task=task, variant=variant, fold=fold)
        trace_stage('numpy_memory_policy', hugepage=os.environ['NUMPY_MADVISE_HUGEPAGE'])
        history_path = work / f'history_fold{fold}.json'
        result = work / f'result_fold{fold}.json'
        epochs = 10 if task == 'cancer' else 50
        if result.exists() and history_path.exists() and (len(json.loads(history_path.read_text())) == epochs):
            return
        torch.set_num_threads(2)
        seed(20260915 + fold)
        root = CANCER_ROOT if task == 'cancer' else MP_ROOT
        folds = json.loads((OUT / f'{task}_folds.json').read_text())
        f = folds[fold]
        sequences, _ = parse_variant(variant)
        loaders = {p: DataLoader(Samples(f[p], root, task, sequences, p == 'train'), batch_size=2, shuffle=p == 'train', num_workers=0, collate_fn=collate, pin_memory=True) for p in f}
        budget = int(float(os.environ.get('NATIVE_PRELOAD_GIB', '0')) * 2 ** 30)
        if budget:
            if 'DCE' in sequences:
                raise ValueError('Preload pilot currently supports auxiliary sequences only')
            estimate = 0
            for loader in loaders.values():
                for row in loader.dataset.rows:
                    for seq in sequences:
                        path = Path(row.get('auxiliary_cache_root', str(root / 'cache'))) / row['exam_id'] / f'{seq}.npy'
                        a = np.load(path, mmap_mode='r', allow_pickle=False)
                        estimate += a.size * 4
                        del a
            trace_stage('preload_plan', bytes=estimate, budget_bytes=budget)
            if estimate > budget:
                raise MemoryError('Full cohort exceeds preload budget')
            for part, loader in loaders.items():
                used = loader.dataset.preload(budget)
                budget -= used
                trace_stage('preload_complete', part=part, bytes=used)
        model = Network(task, variant).cuda()
        if variant not in SINGLES:
            init_from_singles(model, fold)
        labels = json.loads((OUT / 'mp_labels.json').read_text()) if task == 'mp' else None
        text = {}
        if task == 'mp':
            base.OUT = OUT
            text = base.privileged_train(f['train'], labels, fold, work)
            tr = np.array([labels[e] for e in f['train']])
            counts = np.bincount(tr, minlength=3)
            weight = torch.tensor(len(tr) / (3 * counts), device='cuda', dtype=torch.float32)
        else:
            rows = json.loads((CANCER_ROOT / 'manifest.json').read_text())
            wanted = set(f['train'])
            tr = np.array([[r['left_label'], r['right_label']] for r in rows if r['exam_id'] in wanted]).ravel()
            counts = np.bincount(tr, minlength=2)
            weight = torch.tensor(len(tr) / (2 * counts), device='cuda', dtype=torch.float32)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0003 if task == 'cancer' else 0.0002, weight_decay=0.0001)
        scaler = torch.amp.GradScaler('cuda', enabled=task == 'cancer')
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=4, min_lr=1e-06) if task == 'mp' else None
        last = work / f'fold_{fold}_last.pt'
        best_path = work / f'fold_{fold}_best.pt'
        history = []
        best = -1.0
        start = 1
        if last.exists():
            q = torch.load(last, map_location='cuda', weights_only=False)
            model.load_state_dict(q['model'])
            opt.load_state_dict(q['optimizer'])
            scaler.load_state_dict(q['scaler'])
            history = q['history']
            best = q['best']
            start = q['epoch'] + 1
            if scheduler:
                scheduler.load_state_dict(q['scheduler'])
        print('START', task, variant, fold, {k: len(v) for k, v in f.items()}, flush=True)
        trace_stage('resume', next_epoch=start, completed_epochs=len(history))
        for epoch in range(start, epochs + 1):
            if task == 'mp':
                for b in model.branches.values():
                    for p in b.encoder.parameters():
                        p.requires_grad = epoch > 3
            model.train()
            total = n = 0
            t0 = time.time()
            trace_stage('epoch_begin', epoch=epoch)
            for batch, (x, y, valid, eids) in traced_batches(loaders['train'], 'train'):
                started = time.monotonic()
                trace_stage('transfer_begin', epoch=epoch, batch=batch)
                x, valid = device(x, valid, model.seqs)
                y = y.cuda(non_blocking=True)
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                trace_stage('transfer_end', batch=batch, seconds=time.monotonic() - started)
                started = time.monotonic()
                trace_stage('forward_begin', batch=batch)
                with torch.amp.autocast('cuda', dtype=torch.float16 if task == 'cancer' else torch.bfloat16):
                    z, proj = model(x, valid)
                    loss = nn.functional.cross_entropy(z.flatten(0, 1) if task == 'cancer' else z, y.flatten() if task == 'cancer' else y, weight=weight, label_smoothing=0.02)
                    if task == 'mp':
                        import mp_privileged_text_alignment_cv as ref
                        empty = dict(text=np.zeros(128, np.float32), has_text=0.0, teacher=np.ones(3, np.float32) / 3, aux=np.zeros(14, np.float32), aux_mask=np.zeros(14, np.float32))
                        priv = {k: torch.as_tensor(np.stack([text.get(e, empty)[k] for e in eids]), device='cuda', dtype=torch.float32) for k in empty}
                        loss = loss + 0.2 * ref.auxiliary_loss(proj['aux'], priv['aux'], priv['aux_mask'])
                        loss = loss + 0.1 * ref.sce_loss(proj['text'], priv['text'], priv['has_text']) + 0.3 * ref.kd_loss(z, priv['teacher'], priv['has_text'])
                if not torch.isfinite(loss):
                    raise RuntimeError('nonfinite loss')
                torch.cuda.synchronize()
                trace_stage('forward_end', batch=batch, seconds=time.monotonic() - started)
                started = time.monotonic()
                trace_stage('backward_optimizer_begin', batch=batch)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 5 if task == 'cancer' else 1)
                scaler.step(opt)
                scaler.update()
                total += float(loss) * len(eids)
                n += len(eids)
                torch.cuda.synchronize()
                trace_stage('batch_complete', epoch=epoch, batch=batch, backward_optimizer_seconds=time.monotonic() - started)
                faulthandler.dump_traceback_later(120, repeat=True)
            trace_stage('validation_begin', epoch=epoch)
            vm = base.metrics(predict(model, loaders['val'], task), task)
            score = vm['auc' if task == 'cancer' else 'macro_ovr_auc']
            history.append(dict(epoch=epoch, loss=total / n, val=vm, seconds=time.time() - t0))
            trace_stage('checkpoint_begin', epoch=epoch)
            if score > best:
                best = score
                torch.save(model.state_dict(), best_path)
            if scheduler:
                scheduler.step(score)
            tmp = last.with_suffix('.tmp')
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scaler=scaler.state_dict(), scheduler=scheduler.state_dict() if scheduler else None, history=history, best=best, epoch=epoch), tmp)
            tmp.replace(last)
            save_json(history_path, history)
            print(json.dumps(dict(task=task, variant=variant, fold=fold, epoch=epoch, best=best, last=vm, seconds=history[-1]['seconds'])), flush=True)
        model.load_state_dict(torch.load(best_path, map_location='cuda', weights_only=True))
        pred = predict(model, loaders['test'], task)
        save_json(work / f'predictions_fold{fold}.json', pred)
        save_json(result, dict(task=task, variant=variant, fold=fold, best_val_auc=best, metrics=base.metrics(pred, task)))
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['prepare', 'train'])
    p.add_argument('--task', choices=['cancer', 'mp'])
    p.add_argument('--variant', choices=[*SINGLES, 'dce_dwi_t1_t2'], default='dce_dwi_t1_t2')
    p.add_argument('--fold', type=int, choices=range(5), default=0)
    a = p.parse_args()
    if a.stage == 'train' and a.task is None: p.error('--task is required for training')
    if a.task == 'mp' and a.variant != 'dce_dwi_t1_t2':
        p.error('MP uses the complete model')
    prepare() if a.stage == 'prepare' else train(a.task, a.variant, a.fold)
