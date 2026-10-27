"""Prepare/audit the LeWAM information research program without cloud submission."""
from pathlib import Path
import argparse
import json
import os
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import file_sha256, utc_now
from lewam.rich_supervision.research_program import (
    adaptation_split, cost_estimate, coverage_inventory, matched_pair, screen_candidates,
    validate_variant, verify_frozen_paper,
)

PROGRAM = ROOT/'experiments/rich_supervision/research_v2'


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, payload):
    """Publish a complete receipt atomically, refusing even concurrent replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)+'\n'
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.'+path.name+'.', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(encoded); handle.flush(); os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise ValueError(f'Refusing to replace existing evidence: {path}') from exc
    finally:
        if temporary is not None: temporary.unlink(missing_ok=True)


def audit():
    registry = read(PROGRAM/'registry.json')
    ids = [row['id'] for row in registry['variants']]
    if len(ids) != len(set(ids)) or registry['paid_execution_authorized'] is not False:
        raise ValueError('Invalid registry')
    base = read(PROGRAM/'base_model.json')
    for variant in registry['variants']:
        validate_variant(variant)
        matched_pair(base, variant, 'geometry')
    freeze_path = ROOT/'experiments/rich_supervision/evidence/submission-20261027/candidate.json'
    frozen = verify_frozen_paper(ROOT, read(freeze_path))
    split_path = ROOT/'experiments/rich_supervision/evidence/modal/square-from-scratch-20261022-v1/preparation_v2/split.json'
    original = read(split_path)
    split = adaptation_split(original)
    records_path = ROOT/'experiments/rich_supervision/evidence/modal/rss-progress-20261024-v1/collection-v1/records.json'
    coverage = coverage_inventory(read(records_path), original['partitions']['train'])
    if [coverage[key]['count'] for key in ('joint_success', 'all_progress_success', 'progress_only')] != [131, 190, 59]:
        raise ValueError('Historical source population differs')
    native_path = PROGRAM/'local_preflight_evidence/summary.json'
    native = 'not_executed'
    if native_path.exists():
        receipt = read(native_path)
        if receipt['status'] != 'passed_local_native_preflight' or receipt['cloud_jobs'] != 0 or receipt['policy_optimizer_updates'] != 0:
            raise ValueError('Invalid local native preflight receipt')
        expected = {'features.json','gradients.json','inputs.json','invocation.json','simulator.json'}
        if set(receipt['files']) != expected:
            raise ValueError('Incomplete local native preflight evidence')
        for name, sha in receipt['files'].items():
            if file_sha256(native_path.parent/name) != sha:
                raise ValueError(f'Local native preflight evidence changed: {name}')
        native = dict(status=receipt['status'], receipt_sha256=file_sha256(native_path),
            simulator_actions=receipt['simulator_actions'], limitations=receipt['limitations'])
    return dict(status='passed_local_program_audit', checked_at=utc_now(), frozen_step_1=frozen,
        variants=len(ids), coverage=coverage, adaptation_split=split,
        new_cloud_submissions=0, new_policy_fits=0, new_simulator_actions=0,
        native_preflight=native, mechanism_measurements='unmeasured',
        inputs={str(p.relative_to(ROOT)):file_sha256(p) for p in [PROGRAM/'registry.json', PROGRAM/'base_model.json', freeze_path, split_path, records_path]})


def probe(manifest_path):
    import numpy as np
    from lewam.rich_supervision.research_probes import validate_cache, evaluate_classification, evaluate_features
    path = Path(manifest_path).resolve(); manifest = read(path)
    array_path = (path.parent/manifest['arrays']).resolve()
    split_path = (path.parent/manifest['split']).resolve()
    if file_sha256(array_path) != manifest['arrays_sha256'] or file_sha256(split_path) != manifest['split_file_sha256']:
        raise ValueError('Cache/split file hash mismatch')
    split = read(split_path)
    with np.load(array_path, allow_pickle=False) as stored:
        arrays = {key:stored[key] for key in stored.files}
    validate_cache(manifest, arrays, split)
    evaluator = evaluate_classification if manifest.get('task_type') == 'classification' else evaluate_features
    reports = {}
    for key in manifest['features']:
        if evaluator is evaluate_classification:
            reports[key] = evaluator(arrays[key], arrays['targets'], arrays['valid'], arrays['episode_ids'], split)
        else:
            reports[key] = evaluator(arrays[key], arrays['targets'], arrays['valid'], arrays['episode_ids'],
                                     split, previous=arrays.get('previous_targets'))
    return dict(status='completed_cached_feature_probes', evidence_kind=manifest['evidence_kind'],
                manifest_sha256=file_sha256(path), checked_at=utc_now(), representations=reports,
                source_pretraining_exposure=split.get('source_pretraining_exposure', 'unknown'),
                new_policy_fits=0, new_simulator_actions=0, improved_task_success_established=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('audit'); p.add_argument('--output', type=Path)
    sub.add_parser('list')
    p = sub.add_parser('pair'); p.add_argument('variant'); p.add_argument('--supervision', choices=['corrections','geometry','semantic','distillation'], default='geometry'); p.add_argument('--seed', type=int, default=7); p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('estimate'); p.add_argument('--profile', type=Path, required=True); p.add_argument('--scope', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('probe'); p.add_argument('--manifest', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('shortlist'); p.add_argument('--results', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if getattr(args, 'output', None) and args.output.exists():
        parser.error('Output already exists; preserve the previous receipt')
    if args.command == 'audit':
        result = audit()
    elif args.command == 'list':
        result = read(PROGRAM/'registry.json')
    elif args.command == 'pair':
        registry = read(PROGRAM/'registry.json')
        selected = [row for row in registry['variants'] if row['id'] == args.variant]
        if not selected: parser.error('Unknown variant')
        result = dict(status='prepared_unexecuted', pairs=matched_pair(read(PROGRAM/'base_model.json'), selected[0], args.supervision, seed=args.seed), paid_execution_authorized=False)
    elif args.command == 'estimate':
        result = cost_estimate(read(args.profile), read(args.scope))
    elif args.command == 'probe':
        result = probe(args.manifest)
    else:
        result = dict(status='development_shortlist_only', families=screen_candidates(read(args.results)), automatic_launch=False)
    if getattr(args, 'output', None):
        write_new(args.output, result)
        print(json.dumps(dict(status=result.get('status', 'estimate_prepared'), output=str(args.output)), indent=2))
    else:
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
