from __future__ import annotations
import re,math,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
DIRECT_TARGET = re.compile('Miller\\s*[-–]?\\s*Payne|Miller|\\bMP\\s*[1-5ⅠⅡⅢⅣⅤ]|\\bRCB\\b|\\bpCR\\b|病理完全缓解|完全病理缓解|残留(?:浸润)?癌|残余(?:浸润)?癌|残留肿瘤|残余肿瘤|无癌残留|未见癌残留', re.I)

SIDE_WORDS = re.compile('左乳(?:腺)?|右乳(?:腺)?|左侧乳(?:腺)?|右侧乳(?:腺)?|双侧乳(?:腺)?|双乳|外上象限|外下象限|内上象限|内下象限')

TEXT_FIELDS = ('pretreatment_structured_text', 'llm_evidence', 'postop_text_without_direct_target_FOR_REVIEW')

STRUCTURED_TEXT_FIELDS = ('histology_type', 'histology_grade', 'molecular_subtype', 'er_status', 'er_pct', 'pr_status', 'pr_pct', 'her2_status', 'her2_ihc_score', 'her2_fish', 'ki67_pct', 'ar_status', 'ar_pct', 'llm_mri_timepoint', 'llm_biopsy_provenance', 'breast_density', 'enhancement_curve', 'birads_max', 'mri_response_category_POST_ONLY', 'postop_histology_SURGERY_PATH', 'postop_grade_SURGERY_PATH', 'postop_er_pct_SURGERY_PATH', 'postop_pr_pct_SURGERY_PATH', 'postop_her2_status_SURGERY_PATH', 'postop_her2_ihc_SURGERY_PATH', 'postop_her2_fish_SURGERY_PATH', 'postop_ki67_pct_SURGERY_PATH', 'postop_lymphovascular_invasion_SURGERY_PATH', 'treatment_neoadjuvant_POST_ONLY', 'treatment_chemotherapy_POST_ONLY', 'treatment_her2_targeted_POST_ONLY', 'treatment_immunotherapy_POST_ONLY', 'treatment_endocrine_POST_ONLY')

AUX_FIELDS = (('histology_grade', 3.0), ('er_pct', 100.0), ('pr_pct', 100.0), ('ki67_pct', 100.0), ('ar_pct', 100.0), ('postop_grade_SURGERY_PATH', 3.0), ('postop_er_pct_SURGERY_PATH', 100.0), ('postop_pr_pct_SURGERY_PATH', 100.0), ('postop_ki67_pct_SURGERY_PATH', 100.0), ('treatment_neoadjuvant_POST_ONLY', 1.0), ('treatment_chemotherapy_POST_ONLY', 1.0), ('treatment_her2_targeted_POST_ONLY', 1.0), ('treatment_immunotherapy_POST_ONLY', 1.0), ('treatment_endocrine_POST_ONLY', 1.0))

def exam_id(value: object) -> str:
    if pd.isna(value):
        return ''
    text = str(value).strip()
    if text.endswith('.0'):
        text = text[:-2]
    return text.zfill(4)

def meaningful(value: object) -> bool:
    if pd.isna(value):
        return False
    return str(value).strip().lower() not in {'', 'unknown', 'nan', 'none', '-1'}

def clean_text(value: object) -> str:
    if not meaningful(value):
        return ''
    pieces = []
    for sentence in re.split('[\\n。；;]+', str(value)):
        sentence = sentence.strip()
        if not sentence or DIRECT_TARGET.search(sentence):
            continue
        sentence = SIDE_WORDS.sub('乳腺', sentence)
        sentence = re.sub('\\s+', ' ', sentence).strip()
        if sentence:
            pieces.append(sentence)
    return ' '.join(pieces)

def load_clinical(workbook: Path) -> pd.DataFrame:
    frame = pd.read_excel(workbook, sheet_name='全部患者_标签优先')
    frame['exam_id'] = frame['exam_id'].map(exam_id)
    frame['eligible_training_text'] = frame['pretreatment_structured_text'].map(meaningful) & frame['postop_text_without_direct_target_FOR_REVIEW'].map(meaningful)
    texts = []
    has_text = []
    for _, row in frame.iterrows():
        parts = []
        direct = str(row.get('llm_target_leakage', '')) == 'direct_mp_rcb_pcr'
        for field in TEXT_FIELDS:
            if direct and field != 'pretreatment_structured_text':
                continue
            value = clean_text(row.get(field, ''))
            if value:
                parts.append(value)
        for field in STRUCTURED_TEXT_FIELDS:
            value = row.get(field, np.nan)
            if meaningful(value):
                parts.append(f'{field}={value}')
        text = ' '.join(parts)
        texts.append(text)
        has_text.append(bool(text.strip()))
    frame['teacher_text'] = texts
    frame['has_teacher_text'] = has_text
    return frame.set_index('exam_id', drop=False)

def auxiliary_targets(frame: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    output = {}
    for eid, row in frame.iterrows():
        values, masks = ([], [])
        for field, scale in AUX_FIELDS:
            value = pd.to_numeric(pd.Series([row.get(field, np.nan)]), errors='coerce').iloc[0]
            valid = not pd.isna(value) and 0 <= float(value) <= scale
            values.append(float(value) / scale if valid else 0.0)
            masks.append(1.0 if valid else 0.0)
        output[eid] = (np.asarray(values, np.float32), np.asarray(masks, np.float32))
    return output

def prepare_privileged(frame: pd.DataFrame, train_ids: list[str], train_labels: dict[str, int], seed: int, text_dim: int) -> tuple[dict[str, dict[str, np.ndarray | float]], dict]:
    ids = [eid for eid in train_ids if eid in frame.index]
    docs = [str(frame.loc[eid, 'teacher_text'] or '') for eid in ids]
    present = np.asarray([bool(frame.loc[eid, 'has_teacher_text']) for eid in ids])
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), min_df=2, max_features=3000, sublinear_tf=True)
    sparse = vectorizer.fit_transform(docs)
    components = min(text_dim, sparse.shape[0] - 1, sparse.shape[1] - 1)
    if components < 2:
        raise RuntimeError(f'Insufficient text matrix for SVD: {sparse.shape}')
    svd = TruncatedSVD(n_components=components, random_state=seed)
    embedding = svd.fit_transform(sparse).astype(np.float32)
    embedding = normalize(embedding, norm='l2').astype(np.float32)
    if components < text_dim:
        embedding = np.pad(embedding, ((0, 0), (0, text_dim - components)))
    embedding[~present] = 0
    labels = np.asarray([train_labels[eid] for eid in ids], dtype=np.int64)
    teacher = np.full((len(ids), 3), 1 / 3, dtype=np.float32)
    available = np.flatnonzero(present)
    inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    for inner_train, inner_test in inner.split(embedding[available], labels[available]):
        model = LogisticRegression(C=0.3, max_iter=3000, class_weight='balanced', solver='lbfgs')
        model.fit(embedding[available][inner_train], labels[available][inner_train])
        teacher[available[inner_test]] = model.predict_proba(embedding[available][inner_test]).astype(np.float32)
    aux = auxiliary_targets(frame)
    output = {}
    for i, eid in enumerate(ids):
        aux_value, aux_mask = aux[eid]
        output[eid] = {'text': embedding[i], 'has_text': float(present[i]), 'teacher': teacher[i], 'aux': aux_value, 'aux_mask': aux_mask}
    audit = {'train_patients': len(ids), 'paired_text_patients': int(present.sum()), 'tfidf_features': int(sparse.shape[1]), 'svd_components': int(components), 'svd_explained_variance': float(svd.explained_variance_ratio_.sum()), 'aux_observed_counts': {field: int(sum((output[eid]['aux_mask'][j] for eid in ids))) for j, (field, _) in enumerate(AUX_FIELDS)}}
    return (output, audit)

def sce_loss(mri_embedding, text_embedding, mask, alpha=3):
    valid = mask > 0.5
    if not valid.any():
        return mri_embedding.sum() * 0
    x = F.normalize(mri_embedding[valid].float(), dim=-1)
    y = F.normalize(text_embedding[valid].float(), dim=-1)
    return (1 - (x * y).sum(dim=-1)).clamp_min(0).pow(alpha).mean()

def kd_loss(logits, teacher_prob, mask, temperature=2.0):
    valid = mask > 0.5
    if not valid.any():
        return logits.sum() * 0
    student = F.log_softmax(logits[valid].float() / temperature, dim=1)
    teacher = teacher_prob[valid].float().clamp_min(1e-06)
    return F.kl_div(student, teacher, reduction='batchmean') * temperature ** 2

def auxiliary_loss(prediction, target, mask):
    observed = mask.sum(dim=1)
    valid = observed > 0
    if not valid.any():
        return prediction.sum() * 0
    error = F.smooth_l1_loss(torch.sigmoid(prediction.float()), target.float(), reduction='none')
    per_patient = (error * mask).sum(dim=1) / observed.clamp_min(1)
    return per_patient[valid].mean()
