"""Blinded clip-pair assignments and validated single-reviewer annotations."""
from __future__ import annotations
import hashlib
import json
import random

LABELS = {'preserved', 'discarded', 'ambiguous'}


def make_assignments(pairs, *, seed, count=40):
    """Sample all source outcomes uniformly; keep the assignment key private.

    Input rows refer to staged local video names, never arbitrary filesystem paths.
    The public manifest carries neither treatment names nor source outcomes.
    """
    if len(pairs) < count or len({r['takeover_id'] for r in pairs}) != len(pairs):
        raise ValueError('Need enough distinct paired source cases')
    if any(r.get('partition') != 'train' for r in pairs):
        raise ValueError('Only TRAIN correction clips may enter annotation')
    ordered = sorted(pairs, key=lambda r: r['takeover_id'])
    rng = random.Random(seed)
    selected = rng.sample(ordered, count)
    cases, private = [], []
    for i, row in enumerate(selected):
        case_id = f'pair_{i+1:03d}'
        arms = ['reset', 'progress']
        rng.shuffle(arms)
        public = dict(case_id=case_id, takeover_seconds=row['takeover_step']/20,
            clips={side: f'media/{case_id}_{side}.mp4' for side in ('left','right')})
        cases.append(public)
        private.append(dict(case_id=case_id, takeover_id=row['takeover_id'],
            mapping=dict(zip(('left','right'), arms)),
            sources={side: row[arm+'_video'] for side,arm in zip(('left','right'),arms)}))
    manifest = dict(schema_version=1, count=count, cases=cases,
        instructions='For each clip, judge whether the correction preserves useful manipulation progress present at takeover. Use ambiguous if no useful progress is visible or the view is insufficient. Judge progress separately from eventual completion.')
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',',':')).encode()).hexdigest()
    manifest['manifest_sha256'] = digest
    return manifest, dict(manifest_sha256=digest, seed=seed, assignments=private)


def validate_annotation(record, manifest):
    if set(record) != {'case_id','left','right','note','manifest_sha256'}:
        raise ValueError('Unexpected review fields')
    if record['manifest_sha256'] != manifest['manifest_sha256']:
        raise ValueError('Review belongs to a different manifest')
    if record['case_id'] not in {r['case_id'] for r in manifest['cases']}:
        raise ValueError('Unknown review case')
    if record['left'] not in LABELS or record['right'] not in LABELS:
        raise ValueError('Both clips need an allowed judgment')
    if not isinstance(record['note'], str) or len(record['note']) > 2000:
        raise ValueError('Review note too long')
    return dict(record)


def review_complete(records, manifest):
    try:
        validated = [validate_annotation(r,manifest) for r in records]
    except (ValueError, TypeError, KeyError):
        return False
    ids = [r['case_id'] for r in validated]
    return len(ids) == manifest['count'] and len(set(ids)) == len(ids)
