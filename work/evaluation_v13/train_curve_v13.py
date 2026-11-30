"""Pre-registered low-data learning curve & zero-shot synthetic transfer (v13).

Evaluates:
- pretrained (K=0, no fine-tuning)
- synthetic_only (K=0 real images, 3 seeds)
- real_aug vs real_plus_synthetic across K in {1, 2, 4, 8, 16} real training groups/fold
  at matched update budget (150 steps x batch 8, identical 4 real anchors/step).
"""
from pathlib import Path
import hashlib
import json
import platform
import time
import numpy as np
from PIL import Image
import PIL
import torch
import torch.nn.functional as F

from common_v13 import (
    ROOT,
    decode_digits_with_conf,
    load_easyocr_model,
    prep_ocr_tensor,
    read_json,
    save_json,
    sha,
)

OUT = ROOT / 'outputs' / 'parcel_learning_v13'
PRIVATE = ROOT / 'private' / 'sdek_experiment_v13'


def extract_features(model, x: torch.Tensor) -> torch.Tensor:
    v = model.FeatureExtraction(x)
    v = model.AdaptiveAvgPool(v.permute(0, 3, 1, 2)).squeeze(3)
    return model.SequenceModeling[0](v)


def head_forward(model, feat: torch.Tensor) -> torch.Tensor:
    return model.Prediction(model.SequenceModeling[1](feat))


def build_feature_cache(model, ann: dict, syn: dict, protocol: dict):
    cache_path = PRIVATE / 'features_curve.pt'
    if cache_path.exists():
        data = torch.load(cache_path, map_location='cpu', weights_only=False)
        assert data['protocol_sha256'] == sha(OUT / 'protocol.json')
        return data['values'], data['metadata']

    tasks = []
    for i, r in enumerate(ann['rows']):
        tasks.append(('eval', i, -1, ROOT / r['crop']))
        for v in range(protocol['real_augmentation_variants']):
            tasks.append(('real', i, v, ROOT / r['crop']))
    eligible_set = set(protocol['synthetic_eligible_ids'])
    for i, r in enumerate(syn['rows']):
        if r['id'] not in eligible_set:
            continue
        for v in range(protocol['synthetic_augmentation_variants']):
            tasks.append(('synthetic', i, v, OUT / 'synthetic_v13' / r['crop']))

    model.eval()
    feats = []
    meta = []
    started = time.perf_counter()
    with torch.no_grad():
        for k in range(0, len(tasks), 16):
            batch = tasks[k:k + 16]
            xx = []
            for kind, idx, var, path in batch:
                rng = None if var == -1 else np.random.default_rng(
                    271828 + (idx * 1009) + (var * 31) + (0 if kind == 'real' else 1000000)
                )
                xx.append(prep_ocr_tensor(Image.open(path), rng))
            feats.append(extract_features(model, torch.stack(xx)).detach().cpu())
            meta.extend([{'kind': a, 'index': b, 'variant': c} for a, b, c, _ in batch])
            if k % 320 == 0:
                print(json.dumps({'phase': 'curve_features', 'done': min(k + 16, len(tasks)), 'total': len(tasks), 's': round(time.perf_counter() - started, 1)}), flush=True)

    values = torch.cat(feats)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'values': values,
        'metadata': meta,
        'protocol_sha256': sha(OUT / 'protocol.json'),
        'annotations_sha256': sha(PRIVATE / 'annotations_frozen.json'),
    }, cache_path)
    return values, meta


def run_fit(
    model,
    initial_state: dict,
    alphabet: str,
    features: torch.Tensor,
    eval_indices: dict,
    real_indices: dict,
    synth_indices: list,
    ann: dict,
    syn: dict,
    syn_meta: list,
    condition: str,
    k_groups: int,
    fold: int,
    seed: int,
    train_groups: list,
    test_indices: list,
    protocol: dict,
):
    model.load_state_dict(initial_state, strict=True)
    model.eval()
    model.SequenceModeling[1].train()
    model.Prediction.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=protocol['learning_rate'])

    by_group = {g: [i for i, r in enumerate(ann['rows']) if r['split_group'] == g] for g in train_groups}
    rng_anchor = np.random.default_rng(seed + fold * 1000 + k_groups * 10000)
    rng_extra = np.random.default_rng(seed + fold * 1000 + k_groups * 10000 + 123456)
    losses = []
    trace = []
    started = time.perf_counter()

    def draw_real(rng):
        g = train_groups[int(rng.integers(len(train_groups)))]
        i = by_group[g][int(rng.integers(len(by_group[g])))]
        j = real_indices[i][int(rng.integers(len(real_indices[i])))]
        return j, ann['rows'][i]['text'], ann['rows'][i]['id']

    def draw_synth(rng):
        j = synth_indices[int(rng.integers(len(synth_indices)))]
        r = syn['rows'][syn_meta[j]['index']]
        return j, r['text'], r['id']

    steps = protocol['curve_steps']
    for step in range(steps):
        if condition == 'synthetic_only':
            batch = [draw_synth(rng_extra) for _ in range(8)]
            anchor_ids = []
            extra_ids = [z[2] for z in batch]
        else:
            anchor = [draw_real(rng_anchor) for _ in range(4)]
            if condition == 'real_aug':
                extra = [draw_real(rng_extra) for _ in range(4)]
            else:
                extra = [draw_synth(rng_extra) for _ in range(4)]
            batch = anchor + extra
            anchor_ids = [z[2] for z in anchor]
            extra_ids = [z[2] for z in extra]

        x = features[[b[0] for b in batch]]
        target = torch.tensor([alphabet.index(ch) + 1 for _, txt, _ in batch for ch in txt], dtype=torch.long)
        logits = head_forward(model, x)
        log_prob = F.log_softmax(logits, dim=2).permute(1, 0, 2)
        lengths = torch.full((8,), logits.shape[1], dtype=torch.long)
        target_lengths = torch.full((8,), 4, dtype=torch.long)
        loss = F.ctc_loss(log_prob, target, lengths, target_lengths, blank=0, reduction='mean', zero_infinity=False)
        assert torch.isfinite(loss) and float(loss.detach()) >= 0.0
        optimizer.zero_grad()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, protocol['gradient_clip_norm'])
        assert torch.isfinite(grad)
        optimizer.step()
        losses.append(float(loss.detach()))
        trace.append({'step': step, 'anchor_ids': anchor_ids, 'extra_ids': extra_ids})

    model.eval()
    preds = []
    with torch.no_grad():
        for i in test_indices:
            r = ann['rows'][i]
            text, conf = decode_digits_with_conf(head_forward(model, features[eval_indices[i]:eval_indices[i] + 1]), alphabet)[0]
            preds.append({
                'condition': condition,
                'k_groups': k_groups,
                'seed': seed,
                'fold': fold,
                'id': r['id'],
                'group': r['split_group'],
                'expected': r['text'],
                'predicted': text,
                'confidence': round(conf, 6),
            })

    tag = f'{condition}_k{k_groups}_fold{fold}_seed{seed}'
    ckpt_dir = OUT / 'models_curve'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = {k: v.detach().cpu() for k, v in model.state_dict().items() if k.startswith('SequenceModeling.1.') or k.startswith('Prediction.')}
    ckpt_path = ckpt_dir / f'{tag}.pt'
    torch.save(ckpt, ckpt_path)
    record = {
        'condition': condition,
        'k_groups': k_groups,
        'seed': seed,
        'fold': fold,
        'train_groups': train_groups,
        'train_ids': [ann['rows'][i]['id'] for g in train_groups for i in by_group[g]],
        'test_ids': [ann['rows'][i]['id'] for i in test_indices],
        'steps': steps,
        'batch': 8,
        'real_exposures': 0 if condition == 'synthetic_only' else steps * (8 if condition == 'real_aug' else 4),
        'synthetic_exposures': steps * (8 if condition == 'synthetic_only' else (0 if condition == 'real_aug' else 4)),
        'loss_first': losses[0],
        'loss_last': losses[-1],
        'seconds': round(time.perf_counter() - started, 3),
        'model_sha256': sha(ckpt_path),
        'anchor_trace_sha256': hashlib.sha256(json.dumps([z['anchor_ids'] for z in trace]).encode()).hexdigest(),
    }
    save_json(PRIVATE / 'traces_curve' / f'{tag}_trace.json', {'batches': trace, 'losses': losses, 'record': record})
    return record, preds


def main():
    protocol = read_json(OUT / 'protocol.json')
    ann = read_json(PRIVATE / 'annotations_frozen.json')
    syn = read_json(OUT / 'synthetic_v13' / 'manifest.json')
    assert not (PRIVATE / 'curve_predictions.json').exists(), 'Completed curve predictions already frozen'
    assert sha(OUT / 'protocol.json') == read_json(OUT / 'protocol_freeze_receipt.json')['protocol_sha256']
    assert sha(PRIVATE / 'annotations_frozen.json') == protocol['annotations_sha256']
    assert sha(OUT / 'synthetic_v13' / 'manifest.json') == protocol['synthetic_manifest_sha256']
    assert all(sha(ROOT / r['crop']) == r['crop_sha256'] and sha(ROOT / r['image']) == r['source_sha256'] for r in ann['rows'])

    torch.set_num_threads(protocol['threads'])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261130)
    model, alphabet = load_easyocr_model()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in list(model.SequenceModeling[1].parameters()) + list(model.Prediction.parameters()):
        p.requires_grad_(True)
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    features, meta = build_feature_cache(model, ann, syn, protocol)
    eval_indices = {r['index']: j for j, r in enumerate(meta) if r['kind'] == 'eval'}
    real_indices = {i: [j for j, r in enumerate(meta) if r['kind'] == 'real' and r['index'] == i] for i in range(len(ann['rows']))}
    synth_indices = [j for j, r in enumerate(meta) if r['kind'] == 'synthetic']

    result = {
        'scope': protocol['scope'],
        'protocol_sha256': sha(OUT / 'protocol.json'),
        'initial_weights_sha256': protocol['pretrained_weights_sha256'],
        'software': {
            'python': platform.python_version(),
            'torch': torch.__version__,
            'numpy': np.__version__,
            'pillow': PIL.__version__,
            'threads': torch.get_num_threads(),
            'cuda': False,
        },
        'trainable_parameters': trainable,
        'total_parameters': sum(p.numel() for p in model.parameters()),
        'training_records': [],
        'predictions': [],
    }

    # 1. Pretrained baseline (no fine-tuning)
    model.eval()
    with torch.no_grad():
        for i, r in enumerate(ann['rows']):
            text, conf = decode_digits_with_conf(head_forward(model, features[eval_indices[i]:eval_indices[i] + 1]), alphabet)[0]
            result['predictions'].append({
                'condition': 'pretrained',
                'k_groups': 0,
                'seed': None,
                'fold': protocol['folds'][r['split_group']],
                'id': r['id'],
                'group': r['split_group'],
                'expected': r['text'],
                'predicted': text,
                'confidence': round(conf, 6),
            })

    # 2. Pure synthetic zero-shot (K=0 real images!) across 3 seeds
    all_indices = list(range(len(ann['rows'])))
    for seed in protocol['seeds']:
        rec, preds = run_fit(
            model, initial, alphabet, features, eval_indices, real_indices, synth_indices,
            ann, syn, meta, 'synthetic_only', 0, -1, seed, [], all_indices, protocol
        )
        result['training_records'].append(rec)
        result['predictions'].extend(preds)
        print(json.dumps({'phase': 'fit_done', 'tag': f'synthetic_only_k0_seed{seed}', 's': rec['seconds']}), flush=True)

    # 3. Learning curve across K in protocol['k_values'] (grouped 3-fold CV x 3 seeds)
    for k_groups in protocol['k_values']:
        for fold in range(3):
            fold_train_groups = sorted({r['split_group'] for r in ann['rows'] if protocol['folds'][r['split_group']] != fold})
            test_indices = [i for i, r in enumerate(ann['rows']) if protocol['folds'][r['split_group']] == fold]
            for seed in protocol['seeds']:
                rng_sub = np.random.default_rng(seed * 100 + fold * 10 + k_groups)
                if k_groups >= len(fold_train_groups):
                    chosen_groups = list(fold_train_groups)
                else:
                    perm = rng_sub.permutation(len(fold_train_groups))[:k_groups]
                    chosen_groups = [fold_train_groups[idx] for idx in sorted(perm)]
                for cond in ('real_aug', 'real_plus_synthetic'):
                    rec, preds = run_fit(
                        model, initial, alphabet, features, eval_indices, real_indices, synth_indices,
                        ann, syn, meta, cond, k_groups, fold, seed, chosen_groups, test_indices, protocol
                    )
                    result['training_records'].append(rec)
                    result['predictions'].extend(preds)
                print(json.dumps({'phase': 'fit_pair_done', 'k': k_groups, 'fold': fold, 'seed': seed}), flush=True)

    save_json(PRIVATE / 'curve_predictions.json', result)
    print(json.dumps({
        'status': 'CURVE_TRAINING_COMPLETE',
        'fits': len(result['training_records']),
        'prediction_rows': len(result['predictions']),
    }), flush=True)


if __name__ == '__main__':
    main()
