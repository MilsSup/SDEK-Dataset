"""Freeze pre-registered protocol for v13 experiments before any target real predictions."""
from pathlib import Path
import hashlib
import time
from common_v13 import ROOT, read_json, save_json, sha

OUT = ROOT / 'outputs' / 'parcel_learning_v13'
PRIVATE_V12 = ROOT / 'private' / 'sdek_experiment_v12'
PRIVATE_V13 = ROOT / 'private' / 'sdek_experiment_v13'
HERE = Path(__file__).resolve().parent


def main():
    assert not (OUT / 'protocol.json').exists(), 'An existing v13 protocol is immutable'
    assert not (PRIVATE_V13 / 'curve_predictions.json').exists()
    assert not (PRIVATE_V13 / 'ff_predictions.json').exists()

    PRIVATE_V13.mkdir(parents=True, exist_ok=True)
    ann = read_json(PRIVATE_V12 / 'annotations_frozen.json')
    syn = read_json(OUT / 'synthetic_v13' / 'manifest.json')
    optical = read_json(OUT / 'synthetic_v13' / 'assistant_optical_review.json')

    all_syn_ids = {r['id'] for r in syn['rows']}
    assert set(optical['accepted_ids']) | set(optical['unknown_ids']) == all_syn_ids
    assert set(optical['accepted_ids']).isdisjoint(optical['unknown_ids'])
    assert len(ann['rows']) == 25 and len({r['physical_group_provisional'] for r in ann['rows']}) == 25
    for r in ann['rows']:
        assert sha(ROOT / r['image']) == r['source_sha256']
        assert sha(ROOT / r['crop']) == r['crop_sha256']
    save_json(PRIVATE_V13 / 'annotations_frozen.json', ann)

    real_strings = {r['text'] for r in ann['rows']}
    eligible = [
        r['id'] for r in syn['rows']
        if r['eligible_geometry'] and r['text'] not in real_strings and r['id'] in optical['accepted_ids']
    ]
    units = sorted(
        {r['split_group'] for r in ann['rows']},
        key=lambda g: hashlib.sha256(('sdek_digits_cv_20261130:' + g).encode()).hexdigest(),
    )
    assert len(units) == 24
    folds = {g: i % 3 for i, g in enumerate(units)}

    code_files = [
        'common_v13.py',
        'generate_v13.py',
        'fullframe_proposals_v13.py',
        'train_curve_v13.py',
        'fullframe_v13.py',
        'evaluate_v13.py',
        'independent_validate_v13.py',
        'freeze_protocol_v13.py',
    ]
    timing_v12 = read_json(ROOT / 'work' / 'evaluation_v12' / 'thread_timing.json')

    protocol = {
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'scope': (
            'v13 two-part ceiling-free evaluation on 25 real PVZ parcel frames (24 conservative split units): '
            '(1) zero-shot synthetic-only + low-data learning curve K in {1,2,4,8,16}; '
            '(2) end-to-end full-frame automatic localization + OCR with zero manual bounding quads at test time.'
        ),
        'real_images': 25,
        'physical_parcels_provisional': 25,
        'independent_split_units_conservative': 24,
        'annotations_sha256': sha(PRIVATE_V13 / 'annotations_frozen.json'),
        'synthetic_manifest_sha256': sha(OUT / 'synthetic_v13' / 'manifest.json'),
        'synthetic_optical_review_sha256': sha(OUT / 'synthetic_v13' / 'assistant_optical_review.json'),
        'synthetic_eligible_ids': eligible,
        'synthetic_excluded_for_geometry': [r['id'] for r in syn['rows'] if not r['eligible_geometry']],
        'synthetic_exact_real_string_collisions_excluded': [r['id'] for r in syn['rows'] if r['text'] in real_strings],
        'folds': folds,
        'fold_assignment': 'SHA256(sdek_digits_cv_20261130:+group), ascending, modulo 3 (identical to v12)',
        'pretrained_weights_sha256': sha(ROOT / 'work' / 'evaluation_v12' / 'pretrained' / 'english_g2.pth'),
        'pretrained_source_manifest_sha256': sha(ROOT / 'work' / 'evaluation_v12' / 'pretrained' / 'manifest.json'),
        'k_values': [1, 2, 4, 8, 16],
        'curve_steps': 150,
        'batch_size': 8,
        'real_augmentation_variants': 32,
        'synthetic_augmentation_variants': 2,
        'learning_rate': 0.0001,
        'gradient_clip_norm': 5.0,
        'threads': timing_v12['chosen_threads'],
        'seeds': [1301, 1302, 1303],
        'ff_max_proposals': 44,
        'ff_top_k': 8,
        'ff_steps': 180,
        'primary_endpoints': {
            'zero_shot_ocr': 'synthetic_only (K=0 real) vs pretrained on 24 split units',
            'low_data_ocr_auc': 'Mean exact-match over K in {1, 2, 4, 8}: real_plus_synthetic vs real_aug',
            'fullframe_e2e': 'Spatial-verified end-to-end exact match (quads_match and text==expected) on full raw images without manual quads',
        },
        'success_rule': (
            'Confirmed benefit requires at least one pre-declared primary synthetic contrast '
            '(synthetic_only - pretrained, low_data_auc(real_plus_synthetic - real_aug), or '
            'fullframe(real_plus_synthetic_e2e - real_aug_e2e) / synthetic_only_e2e - proposals_pretrained_ocr) '
            'to show positive group mean with paired 95% group bootstrap lower bound > 0 and nonnegative per-seed difference.'
        ),
        'code_sha256': {name: sha(HERE / name) for name in code_files},
        'limits': [
            'Convenience sample of 25 selected frames from one PVZ and photographer; not a blind external multi-office benchmark.',
            'Assistant provisional grouping and annotations; two 5775 parcels linked into one split unit.',
            'Full-frame evaluation covers the 25 selected parcel frames (not all 54 frames or non-4-digit fields).',
        ],
    }
    save_json(OUT / 'protocol.json', protocol)
    save_json(OUT / 'protocol_freeze_receipt.json', {
        'protocol_sha256': sha(OUT / 'protocol.json'),
        'created_utc': protocol['created_utc'],
        'v13_real_predictions_before_freeze': 0,
        'synthetic_eligible_count': len(eligible),
        'synthetic_fullframe_count': len(syn['fullframe_rows']),
    })
    print(json.dumps({
        'status': 'PROTOCOL_FROZEN',
        'protocol_sha256': sha(OUT / 'protocol.json'),
        'eligible_crops': len(eligible),
        'collisions_excluded': len(protocol['synthetic_exact_real_string_collisions_excluded']),
    }, ensure_ascii=False))


if __name__ == '__main__':
    import json
    main()
