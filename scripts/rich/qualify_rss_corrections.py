"""Paired TRAIN-only controller qualification, including hidden-state replay checks."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.rss_study import output_root
from lewam.rich_supervision.rss_corrections import ProgressCorrector, progress_summary
from lewam.rich_supervision.square_corrections import Corrector, scene, controller_digest
from lewam.rich_supervision.square import DATASET_SHA256, prepared_root, array_hash
from scripts.rich.qualify_square_corrections import reference


def snapshot(runtime):
    s = scene(runtime.env.env)
    return dict(state=runtime.state(), image=runtime.image(), scene=s)


def telemetry(task, settled, phase, open_ticks=0):
    s = scene(task)
    return dict(phase=phase, native_success=s['success'], native_grasp=s['grasp'],
        settled_height_m=settled, height_above_settled_m=float(s['nut'][2,3]-settled),
        hand_distance_m=float(np.linalg.norm(s['eef'][:3,3]-s['nut'][:3,3])), open_ticks=open_ticks)


def record_continuation(runtime, ref, xml, initial, prefix, expected, settled, arm, destination):
    """Replay identical executed prefix to restore both physics AND controller internals."""
    image = runtime.reset(xml, initial)
    task = runtime.env.env
    pixels, states, post, actions, records = [image], [], [], [], []
    for action in prefix:
        states.append(runtime.state()); actions.append(action)
        image, _ = runtime.step(action)
        post.append(runtime.state()); pixels.append(image)
        records.append(telemetry(task, settled, 'source_prefix'))
    current = snapshot(runtime)
    state_error = float(np.max(np.abs(current['state']-expected['state'])))
    image_error = int(np.max(np.abs(current['image'].astype(int)-expected['image'].astype(int))))
    if state_error > 1e-10 or image_error != 0:
        raise RuntimeError(f'Paired prefix replay differs: state={state_error}, RGB={image_error}')
    grasps = [r['native_grasp'] for r in records]
    controller = Corrector(ref) if arm == 'reset' else ProgressCorrector(ref, task, grasps, settled)
    initial_phase = controller.phase
    streak = 0
    for _ in range(400-len(prefix)):
        action, info = controller.action(task)
        states.append(runtime.state()); actions.append(action)
        image, _ = runtime.step(action)
        pixels.append(image); post.append(runtime.state())
        info.update(telemetry(task, settled, info['phase'], controller.open_ticks))
        records.append(info)
        valid = info['native_success'] and not info['native_grasp'] and controller.open_ticks >= 12 and info['hand_distance_m'] > .08
        streak = streak+1 if valid else 0
        if streak >= 3 or controller.retries >= 3:
            break
    np.savez_compressed(str(destination)+'.npz', states=np.asarray(states), post_states=np.asarray(post),
        actions=np.asarray(actions), pixels=np.asarray(pixels), success=np.asarray([r['native_success'] for r in records]))
    atomic_json(str(destination)+'.json', records)
    writer = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','224x224',
        '-r','20','-i','pipe:0','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(destination)+'.mp4'], stdin=subprocess.PIPE)
    try:
        for frame in pixels:
            writer.stdin.write(frame.tobytes())
    finally:
        writer.stdin.close()
        assert writer.wait(timeout=30) == 0
    return dict(arm=arm, qualified_success=streak>=3, native_success=any(r['native_success'] for r in records),
        steps=len(actions), takeover_step=len(prefix), initial_controller_phase=initial_phase,
        state_restoration_max_error=state_error, rgb_restoration_max_error=image_error,
        takeover_state_sha256=array_hash(expected['state']), takeover_rgb_sha256=array_hash(expected['image']),
        path=str(destination)+'.npz', trace_sha256=file_sha256(str(destination)+'.npz'),
        video_sha256=file_sha256(str(destination)+'.mp4'), **progress_summary(records,len(prefix)))


def main():
    import h5py
    from lewam.rich_supervision.square_runtime import SquareRuntime
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--storage',type=Path,required=True)
    p.add_argument('--version',default='qualification-v1')
    a = p.parse_args()
    root = output_root(a.storage)
    assert json.loads((root/'diagnostics/diagnostics-v1/diagnostics.json').read_text())['gate']['passed']
    out = root/'qualification'/a.version
    out.mkdir(parents=True,exist_ok=True)
    assert not (out/'invocation.json').exists(), 'No source-attempt retries'
    source = a.storage/'datasets/square/ph/demo_v15.hdf5'
    assert file_sha256(source) == DATASET_SHA256
    split = json.loads((prepared_root(a.storage)/'split.json').read_text())
    episodes = sorted(split['partitions']['train'])[:8]
    atomic_json(out/'invocation.json', dict(episodes=episodes, prefix_source='recorded TRAIN actions replayed live',
        paired_conditions=['first stable grasp above4cm','first stable grasp above10cm'],
        reset_controller_digest=controller_digest(), progress_controller_sha256=file_sha256(ROOT/'lewam/rich_supervision/rss_corrections.py'),
        script_sha256=file_sha256(__file__), created_at=utc_now(), test_access=False))
    records = []
    with h5py.File(source,'r') as h:
        runtime = SquareRuntime(json.loads(h['data'].attrs['env_args']))
        try:
            for episode in episodes:
                group = h['data'][episode]
                ref, xml, initial = reference(runtime, group)
                close = int(ref['close_index'])
                settled = float(np.median(ref['nut'][10:min(30,close),2,3]))
                assert np.isfinite(settled)
                runtime.reset(xml,initial)
                prefix = []; states = {}; streak = 0
                for action in group['actions'][:min(len(group['actions']),300)]:
                    prefix.append(action.copy()); runtime.step(action)
                    s = scene(runtime.env.env)
                    streak = streak+1 if s['grasp'] else 0
                    height = float(s['nut'][2,3]-settled)
                    for label, threshold in [('grasp',.04), ('lifted',.10)]:
                        if label not in states and streak>=3 and height>=threshold:
                            states[label] = (np.asarray(prefix).copy(), snapshot(runtime))
                    if len(states) == 2:
                        break
                for label in ('grasp','lifted'):
                    if label not in states:
                        records.append(dict(episode_id=episode, condition=label, source_available=False))
                        atomic_json(out/'records.json', records)
                        continue
                    prefix, expected = states[label]
                    pair = []
                    for arm in ('reset','progress'):
                        item = record_continuation(runtime,ref,xml,initial,prefix,expected,settled,arm,out/f'{episode}_{label}_{arm}')
                        pair.append(item)
                    records.append(dict(episode_id=episode, condition=label, source_available=True, pair=pair))
                    atomic_json(out/'records.json',records)
                    print(json.dumps(dict(episode=episode, condition=label, successes=[r['qualified_success'] for r in pair])),flush=True)
        finally:
            runtime.close()
    available = [r for r in records if r['source_available']]
    successes = {arm:sum(next(i for i in r['pair'] if i['arm']==arm)['qualified_success'] for r in available) for arm in ('reset','progress')}
    retained = sum(not next(i for i in r['pair'] if i['arm']=='progress')['grasp_lost_before_success_within_20'] for r in available)
    gate = dict(passed=len(available)==16 and successes['progress']>=12 and retained>=14,
        source_pairs=len(available), successes=successes, progress_retains_grasp_first20=retained,
        requirements=dict(pairs=16, progress_completions=12, progress_retained=14),
        reset_is_descriptive_reference=True, no_learning_or_evaluation_submitted=True)
    atomic_json(out/'gate.json',gate)
    print(json.dumps(gate),flush=True)


if __name__=='__main__':
    main()
