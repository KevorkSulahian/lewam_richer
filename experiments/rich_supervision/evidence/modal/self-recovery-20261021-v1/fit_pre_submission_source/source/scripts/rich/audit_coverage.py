"""Audit complete train/validation trajectories and retain phase-covered real rows."""
from pathlib import Path
import argparse
import hashlib
import inspect
import json
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.coverage import persistence, selected_steps, supported_channels
from lewam.rich_supervision.provenance import atomic_json, file_sha256
from lewam.rich_supervision.splits import validate_split, content_hash
from lewam.rich_supervision.task_supervision import snapshot, REGRESSION_NAMES, BINARY_NAMES


def main():
    import h5py
    import hdf5plugin
    import mujoco
    from PIL import Image, ImageDraw
    from lewam.envs.robomimic_gc_env import RoboMimicGCEnv

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--storage', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    q = args.storage / 'q/q-prepare-20261019-v4'
    split = json.loads((q / 'split.json').read_text())
    validate_split(split)
    dataset = args.storage / 'datasets/toolhang.h5'
    if file_sha256(dataset) != split['dataset_sha256']:
        raise ValueError('Dataset identity differs')
    pixels_path = args.storage / 'decomp/toolhang/pixels.npy'
    fingerprint = json.loads((pixels_path.parent / 'source_fingerprint.json').read_text())
    if file_sha256(pixels_path) != fingerprint['decoded_sha256']:
        raise ValueError('Decoded source pixels differ')
    alignment_path = args.storage / 'results/rich_supervision/modal/q-prepare-20261019-v4/q_prepare/oracle_alignment.json'
    alignment = json.loads(alignment_path.read_text())
    if alignment['status'] != 'passed':
        raise ValueError('Existing simulator alignment gate missing')
    pixels = np.load(pixels_path, mmap_mode='r')
    inventory = {e['episode_id']: e for e in split['episodes']}
    env = RoboMimicGCEnv(str(ROOT / 'assets/robomimic_toolhang_env_meta.json'))
    arrays = {}
    records = {}
    episodes = []
    previews = []
    with h5py.File(dataset, 'r') as h:
        first = inventory[split['partitions']['train'][0]]
        env.set_state(h['state'][first['offset']])
        task = env.env.env
        # Reuse the exact visual-group and orientation conventions of the Q gate.
        model = mujoco.MjModel.from_xml_string(env._model_xml)
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=224, width=224)
        options = mujoco.MjvOption()
        options.geomgroup[0] = 0
        options.sitegroup[:] = 0
        for partition in ('train', 'validation'):
            geometries = []
            binaries = []
            rows = []
            ids = []
            full_geometry = []
            full_binary = []
            full_rows = []
            records[partition] = []
            for episode_index, key in enumerate(split['partitions'][partition]):
                episode = inventory[key]
                offset, length = episode['offset'], episode['length']
                states = np.asarray(h['state'][offset:offset+length])
                reg = []
                binary = []
                for state in states:
                    task.sim.set_state_from_flattened(state)
                    task.sim.forward()
                    geometry, flags = snapshot(task)
                    reg.append(geometry)
                    binary.append(flags)
                reg = np.asarray(reg, np.float32)
                binary = np.asarray(binary, np.float32)
                binary = np.column_stack((binary, persistence(binary)))
                chosen = selected_steps(binary, training=partition == 'train')
                geometries.extend(reg[chosen])
                binaries.extend(binary[chosen])
                rows.extend((offset+chosen).tolist())
                ids.extend([key]*len(chosen))
                full_geometry.extend(reg)
                full_binary.extend(binary)
                full_rows.extend(range(offset, offset+length))
                for step in chosen:
                    row = int(offset+step)
                    image = np.ascontiguousarray(pixels[row].transpose(1, 2, 0))
                    records[partition].append({'episode_id': key, 'row': row, 'step': int(step),
                        'image_sha256': hashlib.sha256(image.tobytes()).hexdigest()})
                episodes.append({'partition': partition, 'episode_id': key, 'offset': offset,
                    'length': length, 'selected': len(chosen),
                    'full_positive_counts': binary[:-2].sum(axis=0).tolist(),
                    'selected_positive_counts': binary[chosen].sum(axis=0).tolist(),
                    'last_state_flags': binary[-1, :4].tolist(),
                    'positive_steps': {name: np.flatnonzero(binary[:-2, i] > .5).tolist()
                        for i, name in enumerate(BINARY_NAMES)}})
                if partition == 'train' and episode_index < 4:
                    for step in (0, length//2, length-3):
                        state = states[step]
                        mujoco.mj_resetData(model, data)
                        data.time = state[0]
                        data.qpos[:] = state[1:1+model.nq]
                        data.qvel[:] = state[1+model.nq:]
                        mujoco.mj_forward(model, data)
                        renderer.update_scene(data, camera='agentview', scene_option=options)
                        restored = renderer.render().copy()
                        if alignment.get('vertical_flip'):
                            restored = restored[::-1]
                        source = np.ascontiguousarray(pixels[offset+step].transpose(1, 2, 0))
                        error = float(np.abs(source.astype(float)-restored).mean())
                        previews.append((key, step, source, restored, error, binary[step].tolist()))
                print(json.dumps({'partition': partition, 'episode': key, 'selected': len(chosen),
                    'positive_counts': binary[:-2].sum(axis=0).tolist()}), flush=True)
            arrays[partition+'_geometry'] = np.asarray(geometries, np.float32)
            arrays[partition+'_binary'] = np.asarray(binaries, np.float32)
            arrays[partition+'_rows'] = np.asarray(rows, np.int64)
            arrays[partition+'_episode_ids'] = np.asarray(ids)
            arrays[partition+'_full_geometry'] = np.asarray(full_geometry, np.float32)
            arrays[partition+'_full_binary'] = np.asarray(full_binary, np.float32)
            arrays[partition+'_full_rows'] = np.asarray(full_rows, np.int64)
        renderer.close()
    mask, positive_episodes = supported_channels(arrays['train_binary'], arrays['train_episode_ids'])
    positive = arrays['train_binary'].sum(axis=0)
    if not any(mask):
        raise ValueError('No supported binary supervision')
    errors = np.asarray([r[4] for r in previews])
    checks = {'status': 'passed' if np.median(errors) < 20 and (errors < 25).mean() >= .9 else 'failed',
        'train_only': True, 'checks': [{'episode_id': r[0], 'step': r[1], 'rgb_mae_255': r[4],
            'binary_flags': r[5]} for r in previews], 'median_rgb_mae_255': float(np.median(errors)),
        'thresholds': {'median_rgb_mae_below': 20, 'fraction_below_25': .9}}
    atomic_json(out / 'ending_alignment.json', checks)
    sheet = Image.new('RGB', (448, len(previews)*248), 'white')
    draw = ImageDraw.Draw(sheet)
    for index, item in enumerate(previews):
        key, step, source, restored, error, flags = item
        draw.text((4, index*248+3), f'{key} t={step} recorded | restored; MAE={error:.2f}', fill='black')
        sheet.paste(Image.fromarray(source), (0, index*248+24))
        sheet.paste(Image.fromarray(restored), (224, index*248+24))
    sheet.save(out / 'ending_alignment.png')
    np.savez_compressed(out / 'task_targets.npz', **arrays)
    atomic_json(out / 'records.json', records)
    atomic_json(out / 'episodes.json', episodes)
    old_path = args.storage / 'results/rich_supervision/modal/improve-three-20261020-v1/improvements/task_labels_v2/manifest.json'
    old = json.loads(old_path.read_text())
    manifest = {'status': checks['status'], 'split_sha256': split['sha256'],
        'source_dataset_sha256': split['dataset_sha256'], 'decoded_pixels_sha256': fingerprint['decoded_sha256'],
        'label_sha256': file_sha256(out / 'task_targets.npz'), 'records_sha256': file_sha256(out / 'records.json'),
        'record_identity_sha256': {p: content_hash(records[p]) for p in records},
        'record_counts': {p: len(records[p]) for p in records},
        'full_frame_counts': {p: len(arrays[p+'_full_rows']) for p in records},
        'positive_counts': {p: arrays[p+'_binary'].sum(axis=0).tolist() for p in records},
        'full_positive_counts': {p: np.sum([e['full_positive_counts'] for e in episodes if e['partition'] == p], axis=0).tolist() for p in records},
        'positive_training_episodes': positive_episodes, 'binary_loss_mask': mask,
        'excluded_binary_targets': [n for n, enabled in zip(BINARY_NAMES, mask) if not enabled],
        'pos_weight_train_only': np.clip((len(arrays['train_rows'])-positive)/np.maximum(positive, 1), .5, 20).tolist(),
        'previous_sparse_counts': old['positive_counts'], 'previous_manifest_sha256': file_sha256(old_path),
        'regression_names': REGRESSION_NAMES, 'binary_names': BINARY_NAMES,
        'test_labels_generated': False, 'persistence_final_two_rows': 'unknown and excluded',
        'label_semantics': 'Reconstructed proxies on real recorded states, not human labels or live rollout ground truth',
        'simulator_limitation': 'Dataset metadata robosuite 1.4.1; reconstruction pinned 1.5.1',
        'alignment_receipt_sha256': file_sha256(alignment_path),
        'task_definition_sha256': file_sha256(Path(inspect.getsourcefile(type(task)))),
        'producer_sha256': file_sha256(Path(__file__)), 'elapsed_seconds': time.monotonic()-start}
    atomic_json(out / 'manifest.json', manifest)
    if checks['status'] != 'passed':
        raise ValueError('Ending RGB alignment failed; stop before fitting')
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
