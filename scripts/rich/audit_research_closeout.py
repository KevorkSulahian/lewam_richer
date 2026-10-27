"""Reconcile the research closeout against saved evidence, without cloud access.

This is an independent arithmetic and provenance check, not a repeat of native
simulator validation. It imports no training, simulator, or Modal entrypoints.
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now

EXP = ROOT / 'experiments/rich_supervision'
EVIDENCE = EXP / 'evidence/modal/rss-progress-20261024-v1'
OUTPUT = EXP / 'evidence/research-closeout-20261027/validation.json'


def main(output=OUTPUT):
    sources = {}

    def read(path):
        path = Path(path)
        sources[str(path.relative_to(ROOT))] = file_sha256(path)
        return json.loads(path.read_text())

    result = read(EXP / 'rss_publication/results.json')
    lock = read(EVIDENCE / 'final_lock.json')
    assert result['lock_sha256'] == file_sha256(EVIDENCE / 'final_lock.json')
    assert lock['confirmation_outcomes_used'] is False
    assert lock['selection']['passes'] == lock['selection']['preservation_weight'] == 5
    assert len(lock['models']) == 19
    immutable = read(EVIDENCE / 'report-recovery-v1/immutable_outcomes.json')
    artifact_rows = read(EXP / 'rss_publication/artifact_checks.json')
    artifacts = {(r['case'], r['episode_id']): r for r in artifact_rows}
    assert len(artifact_rows) == len(artifacts) == 1900
    manifest = read(EVIDENCE / 'fresh-evaluation-v2/confirmation.json')
    ids = [r['episode_id'] for r in manifest['records']]
    assert len(ids) == len(set(ids)) == 50
    arrays, initial_fields, seen_artifacts = {}, {}, set()
    for key, model in lock['models'].items():
        noise_rows = []
        for noise in lock['confirmation_noise']:
            case = f"confirmation_{key}_p{model['passes']}_n{noise}"
            path = EVIDENCE / 'evaluations' / case / 'outcome.json'
            row = read(path)
            remote = f'results/rich_supervision/modal/rss-progress-20261024-v1/evaluations/{case}/outcome.json'
            assert file_sha256(path) == immutable[remote]
            assert row['status'] == 'passed' and row['partition'] == 'confirmation'
            assert row['checkpoint_sha256'] == model['checkpoint_sha256']
            assert row['config_sha256'] == model['config_sha256']
            assert row['evaluation_manifest_sha256'] == lock['evaluation_manifest_sha256']
            assert row['flow_seed'] == noise and row['episodes'] == 50
            assert row['new_training_updates'] == 0 and row['old_test_access'] is False
            assert [r['episode_id'] for r in row['records']] == ids
            for record in row['records']:
                artifact_key = (case, record['episode_id'])
                assert type(record['success']) is bool
                assert record['budget'] == lock['native_budget'] == 400
                assert record['video_frames'] == record['steps'] + 1
                assert 0 < record['steps'] <= 400
                for field in ('trace_sha256', 'video_sha256'):
                    assert record[field] == artifacts[artifact_key][field]
                # Matched starting fields must agree across all policies/noises.
                initial = record['initial']
                reference = initial_fields.setdefault(record['episode_id'], initial)
                assert initial == reference
                seen_artifacts.add(artifact_key)
            noise_rows.append([int(r['success']) for r in row['records']])
        arrays[key] = np.array(noise_rows).T
    assert len(seen_artifacts) == 1900
    frozen = arrays['frozen']
    assert frozen.shape == (50, 2)
    assert np.isclose(frozen.mean(), result['frozen_success'], atol=1e-12, rtol=0)

    # Independently implement the recorded case bootstrap; do not call rss_metrics.
    indices = np.random.default_rng(20261024).integers(50, size=(10000, 50))
    recomputed = {}
    for arm, published in result['arms'].items():
        weight = 5 if arm in ('C', 'D') else 0
        candidate = np.array([arrays[f'{arm}_s{seed}_w{weight}'] for seed in (0, 1, 7)])
        assert candidate.shape == (3, 50, 2)
        per_case = (candidate - frozen[None]).mean(axis=(0, 2))
        interval = np.quantile(per_case[indices].mean(axis=1), [.025, .975])
        for measured, expected in [
            (candidate.mean(), published['success']),
            (per_case.mean(), published['difference']),
            (candidate.mean(axis=(1, 2)), published['fit_seed_success']),
            (interval, published['paired_95percent_case_interval']),
        ]:
            assert np.allclose(measured, expected, atol=1e-12, rtol=0), arm
        recomputed[arm] = dict(successes=int(candidate.sum()), rollouts=candidate.size,
                               success=float(candidate.mean()), difference=float(per_case.mean()),
                               paired_95percent_case_interval=interval.tolist())
    assert result['positive_target_met'] is False
    assert result['automatic_model_promotion'] is False

    histories = sorted((EVIDENCE / 'fits').glob('*/history.json'))
    assert len(histories) == 20
    pass_counts = []
    for path in histories:
        history = read(path)
        expected = 10 if '_s7_' in path.parent.name else 5
        assert [r['pass_number'] for r in history] == list(range(1, expected + 1))
        pass_counts.append(expected)
    assert pass_counts.count(10) == 8 and pass_counts.count(5) == 12

    collection = read(EVIDENCE / 'collection-v1/records.json')
    pairs = [r for r in collection if r['pair']]
    assert len(collection) == 240 and len(pairs) == 224
    assert all(r['partition'] == 'train' for r in collection)
    counts = {arm: sum(next(t for t in r['pair'] if t['arm'] == arm)['qualified_success']
                       for r in pairs) for arm in ('reset', 'progress')}
    joint = sum(all(t['qualified_success'] for t in r['pair']) for r in pairs)
    assert counts == dict(reset=131, progress=190) and joint == 131
    human = read(EVIDENCE / 'human_review_completion.json')
    assert human['status'] == 'complete' and human['review_count'] == 40
    assert human['counts']['progress']['preserved'] == 35
    assert human['counts']['reset']['preserved'] == 23

    state = read(EXP / 'evidence/modal/state-flexibility-recovery-v1/flexibility/summary.json')
    state_means = {}
    for name, condition in state['conditions'].items():
        losses = np.asarray(condition['episode_losses'])
        assert losses.shape == (20,) and np.isfinite(losses).all()
        assert condition['updates'] == 600 and set(condition['coverage']) == {10}
        assert len(condition['coverage']) == 960
        state_means[name] = float(losses.mean())
    assert state['rollouts'] == state['simulator_actions_executed'] == 0
    assert state['comparisons']['improved_task_success_established'] is False

    shutdowns = [EVIDENCE / 'study_readback.json',
                 EXP / 'evidence/modal/state-flexibility-recovery-v1/shutdown.json',
                 EXP / 'evidence/modal/rss-mechanism-finish-20261026-v3/shutdown.json']
    recorded_shutdowns = []
    for path in shutdowns:
        receipt = read(path)
        assert receipt['active_own_containers'] == 0
        assert all(value == 'APP_STATE_STOPPED' for value in receipt['app_states'].values())
        recorded_shutdowns.append(dict(path=str(path.relative_to(ROOT)), checked_at=receipt['checked_at']))
    failed = read(EXP / 'evidence/modal/rss-mechanism-finish-20261026-v3/readback.json')
    assert failed['files'] == [] and failed['pilot_authorized'] is False

    build = read(ROOT / 'docs/rss2027/build_receipt.json')
    pdf_checks = read(ROOT / 'docs/rss2027/validation.json')
    assert file_sha256(ROOT / 'docs/rss2027/paper.pdf') == build['pdf_sha256'] == pdf_checks['pdf_sha256']
    for name, digest in build['sources'].items():
        assert file_sha256(ROOT / name) == digest, name
    assert build['submitted'] is False and pdf_checks['submitted'] is False
    documents = [EXP / name for name in [
        'RESEARCH_CLOSEOUT.md', 'RSS_RESULTS_SUMMARY.md', 'RSS_MECHANISM_REPORT.md',
        'STATE_FLEXIBILITY_RECOVERY_REPORT.md', 'IMPLEMENTATION_STATUS.md',
        'PROGRESS_AND_NEXT_STEPS.md', 'README.md', 'RSS_STUDY_STATUS.md',
        'evidence/research-closeout-20261027/review.json',
        'evidence/research-closeout-20261027/previous_manuscript_build_receipt.json',
        'evidence/research-closeout-20261027/previous_manuscript_validation.json',
    ]]
    documents += [ROOT / name for name in [
        'AGENTS.md', 'README.md', 'docs/rss2027/README.md',
        'scripts/rich/build_rss_paper.py', 'scripts/rich/check_rss_paper.py',
    ]]
    for path in documents:
        sources[str(path.relative_to(ROOT))] = file_sha256(path)
    sources[str(Path(__file__).resolve().relative_to(ROOT))] = file_sha256(__file__)
    atomic_json(output, dict(
        status='passed_saved_evidence_closeout', checked_at=utc_now(),
        evidence_cutoff='2026-10-26', assessment='Share with caveats',
        frozen=dict(successes=int(frozen.sum()), rollouts=frozen.size, success=float(frozen.mean())),
        confirmation=recomputed, confirmation_outcome_files=38, confirmation_records=1900,
        saved_artifact_receipt_matches=1900, completed_fit_histories=20,
        source_completions=counts, joint_source_successes=joint,
        state_holdout_means=state_means, saved_shutdowns=recorded_shutdowns,
        mechanism_gate='unmeasured', original_plan='incomplete_deferred',
        new_cloud_submissions=0, new_training_updates=0, new_simulator_actions=0,
        actual_total_spend=None, sources=sources,
        limitations=[
            'Uses saved receipts; no live cloud status or invoice reconciliation.',
            'No new native restoration, model execution, trace decoding or video playback.',
            'Full native/video checks are historical evidence, not repeated by this audit.',
            'Development completion is supported by saved selection receipts and prior report; not all development outcomes are in this checkout.',
            'Intervals condition on one pretrained source and these fitted policies; 50 independent confirmation initializations.',
            'Mechanism gate remains unmeasured; original semantic study remains unexecuted.',
        ]))
    print(json.dumps(dict(status='passed', confirmation_records=1900,
                          frozen_success=float(frozen.mean()), primary=recomputed['D'],
                          output=str(output)), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT,
                        help='Write a new dated receipt without replacing a prior audit')
    main(parser.parse_args().output.resolve())
