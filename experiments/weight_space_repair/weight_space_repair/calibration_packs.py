"""Build temporal packs from completed saved traces; no model or simulator calls."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .calibration_preparation import ExposureRegistry, temporal_pack


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trace_events(path, expected_sha256):
    if digest(path) != expected_sha256:
        raise ValueError('saved trace hash mismatch')
    with np.load(path, allow_pickle=False) as trace:
        actions = trace['actions']
        steps = trace['replan_step'].reshape(-1)
        chunks = trace['chunk']
        rgb = trace['rgb']
        if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all():
            raise ValueError('finite seven-channel actions required')
        # Mechanical temporal coverage, never inferred grasp/contact ground truth.
        transitions = np.flatnonzero(np.diff(actions[:, 6] > 0)) + 1
        anchors = set([0, len(actions)-1, *map(int, transitions)])
        indices = sorted({max(0, min(len(actions)-1, a+d)) for a in anchors for d in (-2, 0, 2)})
        events = []
        for index in indices:
            eligible = np.flatnonzero(steps <= index)
            if not len(eligible):
                raise ValueError('action has no preceding replan')
            slot = int(eligible[-1])
            events.append(dict(action_index=index, evidence_kind='observation',
                description='saved command near episode boundary or gripper sign transition; not a contact label',
                trace_sha256=expected_sha256, executed_action=actions[index].tolist(),
                replan_step=int(steps[slot]), predicted_chunk_normalized=chunks[slot].tolist(),
                rgb_frame_sha256=hashlib.sha256(rgb[index].tobytes()).hexdigest(),
                rgb_frame_index=index))
        return events


def build(run, registry_path, output):
    run, output = Path(run), Path(output)
    if not (run/'completion.json').exists():
        raise ValueError('completed source run required')
    registry = ExposureRegistry(json.loads(Path(registry_path).read_text())['cases'])
    intent = json.loads((run/'intent.json').read_text())
    profiles = json.loads((Path(intent['setup_root'])/'profiles_private.json').read_text())
    packs = []
    for session in intent['sessions']:
        root = run/session['session_id']
        seen = set()
        for record in sorted((root/'forward_requests').glob('*.json')):
            dispatch = json.loads(record.read_text())
            if dispatch.get('status') != 'complete' or dispatch.get('kind') != 'rollout':
                continue
            for case, models in dispatch['result'].items():
                if case in seen or 'original' not in models:
                    continue
                seen.add(case)
                row = models['original']
                path = root/'kernel/work/forward'/row['trace_result_array']
                pack = temporal_pack(registry, case,
                    source_sha256=profiles[session['profile']]['checkpoint_sha256'],
                    events=trace_events(path, row['trace_sha256']))
                pack.update(session=session['session_id'], native_success=row['native_success'],
                    saved_geometry_samples=row['samples'], geometry_units=row['geometry_units'],
                    trace_path=str(path.resolve()), dispatch_sha256=digest(record),
                    command_units=row['action_dimensions'],
                    coverage_limit='sign transitions and boundaries only; contact/lift events not reconstructed',
                    predicted_chunk_units='checkpoint-normalized actions; not directly comparable to executed commands')
                packs.append(pack)
    if not packs:
        raise ValueError('no saved source episodes')
    output.mkdir(parents=True, exist_ok=False)
    (output/'temporal_packs_private.json').write_text(json.dumps(packs, indent=2)+'\n')
    receipt = dict(packs=len(packs), events=sum(len(p['events']) for p in packs),
        source_run=str(run.resolve()), registry_sha256=digest(registry_path),
        packs_sha256=digest(output/'temporal_packs_private.json'),
        native_predictions=0, simulator_actions=0, llm_calls=0,
        public_export=False, interpretation='retrospective preparation, not new causal evidence')
    (output/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    for key in ('run', 'registry', 'output'):
        parser.add_argument('--'+key, required=True)
    args=parser.parse_args()
    print(json.dumps(build(args.run, args.registry, args.output), indent=2))
