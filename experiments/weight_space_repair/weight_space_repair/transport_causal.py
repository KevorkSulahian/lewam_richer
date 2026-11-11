"""Transport-command interventions with online past-only anchor and exact replay.

Reconstructs simulator/controller state, policy history/buffers and RNG by replaying
an identical prefix, rather than assuming a flattened MuJoCo state is sufficient.
This is an outcome-conditioned discovery experiment, not a deployable controller.
"""
import json
from pathlib import Path
import time

import numpy as np
import torch

from .checkpoints import load_state_dict, sha256_file
from .native import CapturePolicy, digest, pixels_info, policy_env
from .wsp_io import atomic_json


def assert_prefix(reference, candidate, stop):
    for key, end in [('states', stop), ('actions', stop), ('rgb', stop+1)]:
        if not np.array_equal(reference[key][:end], candidate[key][:end]):
            raise ValueError(f'prefix differs: {key}')
    mask = reference['replan_step'] < stop
    n = int(mask.sum())
    for key in ('replan_step', 'z', 'pad', 'noise', 'chunk'):
        if not np.array_equal(reference[key][:n], candidate[key][:n]):
            raise ValueError(f'policy prefix differs: {key}')


def command_transform(raw, arm):
    raw = np.asarray(raw)
    if raw.shape != (7,) or not np.isfinite(raw).all():
        raise ValueError('finite seven-coordinate raw command required')
    result = raw.copy()
    result[list(arm['coordinates'])] *= arm['multiplier']
    return result


def stage_sample(runtime, initial_z):
    task = runtime.env.env; nut = task.nuts[task.nut_id]; data = task.sim.data
    n = data.body_xpos[task.obj_body_id[nut.name]].copy()
    peg = data.body_xpos[task.peg1_body_id].copy()
    grasp = bool(task._check_grasp(task.robots[0].gripper, nut.contact_geoms))
    return dict(grasp=grasp, height=float(n[2]-initial_z),
                peg_xy=float(np.linalg.norm((n-peg)[:2])), on_peg=bool(task.on_peg(n,task.nut_id)))


def transport_ready(samples):
    return (len(samples) >= 11 and all(s['grasp'] for s in samples[-3:])
            and samples[-1]['height'] >= .04 and samples[-1]['peg_xy'] >= .06
            and not samples[-1]['on_peg'])


def branch_rollout(model, cfg, runtime, xml, state, case, reference, event, arm, output,
                   *, maximum_seconds):
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    atomic_json(output/'intent.json', dict(case=case, event=event, arm=arm))
    policy = CapturePolicy(model, cfg, frameskip=5, action_dim=7, num_exec_actions=2,
                           flow_seed=case['flow_seed'])
    policy_env(policy)
    states, actions, images = [], [], []
    samples, raw_commands, transformed_commands = [], [], []
    detected = None
    started = time.monotonic(); success = False; prefix_verified = False
    def arrays():
        result = dict(states=np.asarray(states), actions=np.asarray(actions), rgb=np.asarray(images),
                      final_state=runtime.state())
        if policy.replans:
            result.update({k: np.concatenate([r[k] for r in policy.replans])
                           for k in ('z', 'pad', 'noise', 'chunk')})
            result['replan_step'] = np.array([r['step'] for r in policy.replans])
        return result
    try:
        image = runtime.reset(xml, state, seed=case['environment_seed'])
        if digest(runtime.state()) != case['state_sha256'] or digest(image) != case['rgb_sha256']:
            raise ValueError('initial state or RGB mismatch')
        images.append(image)
        task = runtime.env.env
        initial_z = float(task.sim.data.body_xpos[task.obj_body_id[task.nuts[task.nut_id].name]][2])
        with torch.inference_mode():
            for step in range(case['horizon']):
                if time.monotonic()-started > maximum_seconds:
                    raise TimeoutError('native branch time cap; no retry')
                # Verify the entire regenerated pre-intervention prefix BEFORE editing.
                if detected is None and transport_ready(samples):
                    detected = step
                    if detected != event['branch_action']:
                        raise ValueError('online transport anchor differs from saved anchor')
                    current = arrays()
                    # At step zero no replan exists; the initial state/RGB checks suffice.
                    if step:
                        assert_prefix(reference, current, step)
                    if not np.array_equal(runtime.state(), reference['states'][step]):
                        raise ValueError('branch state differs')
                    prefix_verified = True
                raw = policy.get_action(pixels_info(policy, image))[0]
                transformed = command_transform(raw, arm) if detected is not None and detected <= step < detected+20 else raw.copy()
                raw_commands.append(raw.copy()); transformed_commands.append(transformed.copy())
                command = np.clip(transformed, -1, 1).astype(np.float32)
                states.append(runtime.state()); actions.append(command)
                image, success = runtime.step(command); images.append(image)
                samples.append(stage_sample(runtime, initial_z))
                if success:
                    break
        trace = arrays()
        if not prefix_verified:
            raise ValueError('episode ended before planned branch')
        if arm['multiplier'] == 1.:
            equality = {k: np.array_equal(reference[k], trace[k]) for k in reference}
            if not all(equality.values()):
                raise ValueError(f'no-op full replay differs: {equality}')
        np.savez_compressed(output/'trace.npz', **trace)
        np.savez_compressed(output/'commands.npz', raw=np.asarray(raw_commands), transformed=np.asarray(transformed_commands))
        atomic_json(output/'stages.json', samples)
        result = dict(success=bool(success), steps=len(actions), seconds=time.monotonic()-started,
                      trace_sha256=sha256_file(output/'trace.npz'), prefix_exact=True,
                      full_replay_exact=arm['multiplier']==1., intervention_actions=sum(detected <= i < detected+20 for i in range(len(actions))),
                      commands_sha256=sha256_file(output/'commands.npz'),
                      stages_sha256=sha256_file(output/'stages.json'),
                      clipping_coordinates=int(np.count_nonzero(np.abs(transformed_commands)>1)),
                      event=event, arm=arm)
        atomic_json(output/'outcome.json', result)
        return result
    except BaseException as exc:
        np.savez_compressed(output/'partial_trace.npz', **arrays())
        atomic_json(output/'failure.json', dict(error=f'{type(exc).__name__}: {exc}', steps=len(actions)))
        raise


def run(contract_path):
    from lewam.models.lewam import build_model
    from lewam.rich_supervision.square_runtime import SquareRuntime
    import h5py
    contract_path = Path(contract_path); c = json.loads(contract_path.read_text())
    if c['paid_cap_usd'] != 0 or c['llm_calls'] != 0 or c['retries'] != 0 or c['stage'] != 'discovery':
        raise ValueError('only bounded local discovery allowed')
    if (c['status'] != 'authorized_local_frozen' or len(c['cases']) != 32 or len(c['arms']) != 4
            or c['maximum_seconds'] > 21600 or c['maximum_episodes'] != 120 or c['maximum_actions'] != 48000):
        raise ValueError('scope exceeds local screen')
    if c['arms'] != dict(noop=dict(coordinates=[0,1],multiplier=1.), attenuation=dict(coordinates=[0,1],multiplier=.5), converse=dict(coordinates=[0,1],multiplier=1.5), axis_control=dict(coordinates=[2],multiplier=.5)):
        raise ValueError('missing exact no-op')
    for p, h in c['hashes'].items():
        if sha256_file(p) != h:
            raise ValueError(f'hash changed: {p}')
    root = Path(c['output']); root.mkdir(parents=True, exist_ok=False)
    atomic_json(root/'intent.json', dict(contract=c, contract_sha256=sha256_file(contract_path)))
    started = time.monotonic(); runtime = None; rows = []
    try:
        cfg = json.loads(Path(c['config']).read_text())
        with h5py.File(c['dataset']) as h:
            metadata = json.loads(h['data'].attrs['env_args'])
        for item in c['cases']:
            checkpoint = c['checkpoints'][item['source']]
            state_dict = load_state_dict(checkpoint)
            model = build_model(cfg).cuda().eval().requires_grad_(False)
            model.load_state_dict(state_dict, strict=True)
            case = json.loads(Path(item['case']).read_text())
            state = np.load(item['state']); xml = Path(item['xml']).read_text()
            with np.load(item['trace']) as z:
                reference = {k: z[k] for k in z.files}
            event = item['event']
            if case['horizon'] != 400: raise ValueError('unexpected horizon')
            if event is None:
                rows.append(dict(source=item['source'], index=item['index'], status='ineligible_no_replacement'))
                atomic_json(root/'rows.json', rows)
                del model
                continue
            runtime = SquareRuntime(metadata, seed=case['environment_seed'])
            outcomes = {}
            # Qualification is mandatory before any nonzero branch, regardless of JSON order.
            for name in ['noop', *[a for a in c['arms'] if a != 'noop']]:
                remaining = min(c['maximum_case_seconds'], c['maximum_seconds']-(time.monotonic()-started))
                if remaining <= 0:
                    raise TimeoutError('total time cap')
                outcomes[name] = branch_rollout(model, cfg, runtime, xml, state, case, reference,
                    event, c['arms'][name], root/f"{item['source']}_{item['index']:03d}"/name,
                    maximum_seconds=remaining)
                atomic_json(root/'progress.json', dict(source=item['source'], index=item['index'], arm=name,
                    completed_case_count=len(rows), seconds=time.monotonic()-started))
                print(json.dumps(dict(source=item['source'], index=item['index'], arm=name,
                                      success=outcomes[name]['success'], steps=outcomes[name]['steps'])), flush=True)
            if any(not torch.equal(v.cpu(), state_dict[k]) for k, v in model.state_dict().items()):
                raise ValueError('source weights mutated')
            runtime.close(); runtime = None
            rows.append(dict(source=item['source'], index=item['index'], event=event, outcomes=outcomes))
            atomic_json(root/'rows.json', rows)
            del model
        result = dict(status='complete', rows=rows, seconds=time.monotonic()-started,
                      simulator_actions=sum(o['steps'] for r in rows for o in r.get('outcomes', {}).values()),
                      episodes=sum(len(r.get('outcomes', {})) for r in rows), paid_usd=0, llm_calls=0,
                      interpretation='Outcome-conditioned event-local discovery; no retained weight edit or confirmation')
        atomic_json(root/'completion.json', result)
        return result
    except BaseException as exc:
        atomic_json(root/'failure.json', dict(status='incomplete_no_retry', error=f'{type(exc).__name__}: {exc}'))
        raise
    finally:
        if runtime is not None:
            runtime.close()
