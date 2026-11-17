# CaMPR

Formal model training code and environment dependencies for CaMPR.

This training-only release is extracted from the server implementation of the two-phase, four-sequence cancer-to-Miller–Payne (MP) pipeline. It includes the sequence encoder pretraining required by the complete model and the complete model training. Sequence-combination experiments and guidance-removal experiments are excluded.

## Environment

Linux, Python 3.12, an NVIDIA GPU compatible with CUDA 12.8, and sufficient RAM/storage for the privately prepared image tensors are required. The training loop uses CUDA and Linux file locks.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-torch.txt
python -m pip install -r requirements.txt
```

Versions were read from the server training environment. This release contains dependency specifications, not a copied virtual environment.

## Private inputs

Set `CAMPR_ROOT` to a private workspace; the default is the directory containing the code. Prepare these files locally before running:

- `data/cancer/manifest.json`: original eligible cancer cohort manifest (the original protocol requires at least 1100 examinations).
- `data/mp/manifest.json`: original 591-examination MP cohort manifest.
- `data/mp/mp_folds.json`: original five-fold MP train/validation/test assignment.
- `data/mp_reference_config.json`: a local JSON object with `clinical_workbook` pointing to the private clinical workbook.

Each manifest row needs `exam_id`, `hold_reasons` (empty for eligible records), `two_phase_cache` (path to the local DCE NPY tensor), and `auxiliary_cache_root`. Cancer rows need `left_label`, `right_label` and `two_phase_sources`, with the two distinct source `pixel_sha256` values used for duplicate-content grouping. MP rows need `mp_label` (0, 1, or 2).

Auxiliary arrays are resolved as `<auxiliary_cache_root>/<exam_id>/<sequence>.npy` for DWI, T1 and T2. They contain the prepared image and mask channels with shape `[2, 2, depth, height, width]`. DCE source arrays have shape `[2, channels, depth, height, width]` with precontrast first, postcontrast second and mask last. DCE channels are normalized precontrast, postcontrast, their difference, and the mask. Inputs retain their per-sequence depth and are padded during batching to 192 × 192 in-plane.

The clinical workbook uses sheet `全部患者_标签优先`; required column handling is defined in `mp_privileged_text_alignment_cv.py`. Text and clinical targets fit only on the training partition. Validation and test model inputs are MRI-only.

Patient-level manifests, fold lists, clinical workbooks and image tensors are deliberately absent. This repository alone cannot reproduce the cohort results without authorized private inputs. Image conversion, segmentation and cohort reconstruction are outside this training-only release.

## Formal training

```bash
export CAMPR_ROOT=/absolute/path/to/private/workspace
export CUDA_VISIBLE_DEVICES=0
bash run_training.sh
```

The launcher prepares cancer content-grouped folds and loads the private MP folds, then runs five folds of required DCE/DWI/T1/T2 encoder pretraining, complete four-sequence cancer training and complete four-sequence MP training. Each complete model initializes from its same-fold sequence encoders, matching the source implementation. Cancer stages run 10 epochs; MP runs 50 epochs. Existing last checkpoints support resuming.

A single complete-model training job can be launched after preparation and its required encoder pretraining:

```bash
python train.py train --task cancer --variant dce_dwi_t1_t2 --fold 0
python train.py train --task mp --variant dce_dwi_t1_t2 --fold 0
```

All generated checkpoints, logs, predictions and summaries are written under `$CAMPR_ROOT/outputs/`. Keep this private workspace outside the repository when possible. No generated outputs are included in Git.

## Included modules

- `train.py`: formal training, fold preparation, full model, optimization and validation used for checkpoint selection.
- `encoders.py`, `native_cancer_mp_pipeline.py`: image encoders, depth pooling, task metrics and training guidance integration.
- `native_two_phase_dataset.py`, `native_multiseq_dataset.py`, `native_float32_cache.py`: prepared tensor loading, normalization, optional existing-cache reads and batching.
- `mp_privileged_text_alignment_cv.py`: training-only text alignment, distillation and clinical auxiliary targets/losses.
- `runtime.py`: portable workspace paths and atomic JSON writing.

Historical module names are retained for compatibility; experimental drivers and alternative model variants have been removed. Server-specific absolute paths were replaced with `CAMPR_ROOT` and local input paths. Legacy cohort-cache discovery was removed: tensor paths must resolve through the supplied private manifests.

## Validation

The training entry point imports successfully in the server environment. Synthetic inputs passed forward and backward checks for the four required sequence encoders, complete cancer model and complete MP model. Training-only guidance target generation and losses also passed synthetic checks. No full cohort retraining was performed for this packaging step.

## Upload scope

Only source, launcher, documentation and dependency specifications are tracked. No raw/processed patient data, original cohort manifests, ablation drivers, pretrained weights, checkpoints, experiment results or credentials are included.
