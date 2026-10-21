"""Seeded, episode-noise-isolated diagnostic; historical native scores stay separate."""
from pathlib import Path
from copy import deepcopy
import argparse
import hashlib
import importlib
import inspect
import json
import os
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.coverage import FLOW_SEEDS, episode_action_noise
from lewam.rich_supervision.self_recovery import RUN_ID
from lewam.rich_supervision.provenance import atomic_json, file_sha256
from lewam.rich_supervision.replay import array_sha256, seeded_base_initializer, validate_execution_masks
from lewam.rich_supervision.splits import validate_split, content_hash
from scripts.rich.diagnose_replay import controller_values, HIDDEN


def main():
    import numpy as np
    import torch
    import h5py
    import hdf5plugin
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot', choices=['frozen', 'ordinary', 'recovery'], required=True)
    p.add_argument('--flow-seed', type=int, choices=FLOW_SEEDS, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    storage = Path(os.environ['STABLEWM_HOME'])
    split = json.loads((storage / 'q/q-prepare-20261019-v4/split.json').read_text())
    validate_split(split)
    inventory = {e['episode_id']: e for e in split['episodes']}
    records = [{'episode_id': key, 'ep_idx': inventory[key]['ep_idx'], 'start_step': 0,
        'goal_offset': inventory[key]['length']-1, 'budget': 2*(inventory[key]['length']-1),
        'state_sha256': inventory[key]['initial_state_sha256']} for key in split['partitions']['validation']]
    assert len(records) == 30
    with h5py.File(storage / 'datasets/toolhang.h5', 'r') as h:
        for record in records:
            state = np.ascontiguousarray(h['state'][inventory[record['episode_id']]['offset']])
            if hashlib.sha256(state.tobytes()).hexdigest() != record['state_sha256']:
                raise ValueError('Initialization identity differs')
    if args.snapshot == 'frozen':
        from lewam.rich_supervision.matched import verify_checkpoint
        policy, source, expected = verify_checkpoint(storage, 'frozen')
    else:
        registry = json.loads((storage / 'results/rich_supervision/modal' / RUN_ID / 'self_recovery_fit/checkpoints.json').read_text())
        entry = registry['candidates'][args.snapshot]
        policy, expected = entry['policy'], entry['sha256']
        source = storage / 'checkpoints' / policy
        if registry['run_id'] != RUN_ID or file_sha256(source / 'lewam_best.pt') != expected:
            raise ValueError('Declared snapshot identity differs')
    from lewam.rich_supervision.finetuning import validate_finetuning_run
    validate_finetuning_run(json.loads((source / 'ft_run.json').read_text()), split['sha256'], 'validation')
    torch.set_num_threads(8)
    torch.set_num_interop_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    process_seed = 71000
    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)
    torch.cuda.manual_seed_all(process_seed)
    import stable_worldmodel as swm
    from stable_worldmodel.world.env_pool import EnvPool
    from lewam.eval.policy import LeWAMPolicy
    from robosuite.environments.base import MujocoEnv
    native = importlib.import_module('scripts.eval_lewam')
    native.register_env('swm/RoboMimicGC-v0')
    module = importlib.import_module('lewam.envs.robomimic_gc_env')
    environment = module.RoboMimicGCEnv
    created = []
    initial = []
    arrays = {}
    original_factory = module.create_env_from_metadata
    MujocoEnv.__init__ = seeded_base_initializer(MujocoEnv.__init__, lambda: len(created), process_seed)
    def factory(*a, **kw):
        index = len(created)
        np.random.seed(process_seed+index)
        random.seed(process_seed+index)
        env = original_factory(*a, **kw)
        assert env.env.seed == process_seed+index
        created.append(env)
        return env
    module.create_env_from_metadata = factory
    original_init = environment.__init__
    def init(self, *a, **kw):
        self._coverage_index = len(created)
        original_init(self, *a, **kw)
    environment.__init__ = init
    original_reset = environment.reset
    def reset(self, *a, **kw):
        np.random.seed(process_seed+self._coverage_index)
        random.seed(process_seed+self._coverage_index)
        return original_reset(self, *a, **kw)
    environment.reset = reset
    original_set_state = environment.set_state
    def set_state(self, state):
        original_set_state(self, state)
        index = self._coverage_index
        values = {'state': np.asarray(self.env.get_state()['states']).copy(),
            'rgb': np.asarray(self.render()).copy(), **{f'controller_{k}': v for k, v in controller_values(self).items()}}
        data = self.env.env.sim.data
        values.update({f'hidden_{k}': np.asarray(getattr(data, k)).copy() for k in HIDDEN if hasattr(data, k)})
        for key, value in values.items():
            arrays[f'initial_{index}_{key}'] = value
        initial.append({'episode_id': records[index]['episode_id'],
            'values': {key: array_sha256(value) for key, value in values.items()},
            'private_rng_state': deepcopy(self.env.env.rng.bit_generator.state)})
    environment.set_state = set_state
    noise_trace = []
    # Explicit per-episode/replan noise; no draws from a shared changing-size batch.
    def propose(self, info_dict, replan, history, history_pad):
        if not hasattr(self, '_coverage_replans'):
            self._coverage_replans = [0]*len(records)
        if self.goal_type != 'none':
            raise ValueError('This controlled protocol is declared only for goal_type=none')
        noise, seeds = episode_action_noise(self.model, [records[i]['episode_id'] for i in replan],
            args.flow_seed, [self._coverage_replans[i] for i in replan], self.device)
        for index in replan:
            self._coverage_replans[index] += 1
        result = self.model.predict_actions(history, history_pad, action_noise=noise)
        noise_trace.append({'step': len(actions), 'environments': list(replan), 'seeds': seeds,
            'noise_sha256': [array_sha256(row.cpu().numpy()) for row in noise],
            'proposal_sha256': [array_sha256(row.detach().cpu().numpy()) for row in result]})
        return result[:, :self.num_exec_actions]
    LeWAMPolicy._propose = propose
    actions, states, post_states, masks, terms, truncs, inputs = [], [], [], [], [], [], []
    original_actions = swm.World._get_actions
    def get_actions(self):
        states.append(np.stack([np.asarray(e.unwrapped.env.get_state()['states']).copy() for e in self.envs.envs]))
        inputs.append([array_sha256(np.asarray(row)) for row in self.infos['pixels']])
        result = original_actions(self)
        actions.append(np.asarray(result).copy())
        return result
    swm.World._get_actions = get_actions
    original_step = EnvPool.step
    def step(self, actions, mask=None):
        masks.append(np.ones(self.num_envs, bool) if mask is None else np.asarray(mask, bool).copy())
        result = original_step(self, actions, mask=mask)
        post_states.append(np.stack([np.asarray(e.unwrapped.env.get_state()['states']).copy() for e in self.envs]))
        terms.append(np.asarray(result[2]).copy())
        truncs.append(np.asarray(result[3]).copy())
        return result
    EnvPool.step = step
    original_evaluate = swm.World.evaluate
    result = {}
    def evaluate(self, *a, **kw):
        native_result = original_evaluate(self, *a, **kw)
        result['episode_successes'] = np.asarray(native_result['episode_successes'], bool).tolist()
        return native_result
    swm.World.evaluate = evaluate
    def allowlist(dataset, num_eval, policy_seed, goal_offset_steps, **kw):
        if num_eval != len(records) or policy_seed != args.flow_seed or not kw['full_traj']:
            raise ValueError('Undeclared evaluation invocation')
        return [r['ep_idx'] for r in records], [0]*len(records), [r['goal_offset'] for r in records]
    native.sample_eval_episodes = allowlist
    import stable_worldmodel.data.utils as data_utils
    data_utils.get_cache_dir = lambda *a, **kw: str(out / 'native_output')
    from hydra import initialize_config_dir, compose
    with initialize_config_dir(version_base='1.3', config_dir=str(ROOT / 'configs/eval')):
        cfg = compose(config_name='toolhang', overrides=[f'policy={policy}', f'seed={args.flow_seed}',
            'eval.num_eval=30', 'eval.mode=lewam_policy', 'eval.full_traj=true',
            'eval.task_only=true', f'cache_dir={storage}'])
    native.main.__wrapped__(cfg)
    if len(created) != 30 or len(initial) != 30:
        raise ValueError('Initialization count differs')
    arrays.update(actions=np.stack(actions), states=np.stack(states), post_states=np.stack(post_states),
        execution_masks=np.stack(masks), terminated=np.stack(terms), truncated=np.stack(truncs),
        policy_input_hashes=np.asarray(inputs, dtype='S64'))
    validate_execution_masks(arrays['execution_masks'], arrays['terminated'], arrays['truncated'], [r['budget'] for r in records])
    if not np.array_equal(arrays['terminated'].any(axis=0), result['episode_successes']):
        raise ValueError('Native success flags and trace disagree')
    np.savez_compressed(out / 'traces.npz', **arrays)
    atomic_json(out / 'noise_trace.json', noise_trace)
    atomic_json(out / 'allowlist.json', records)
    video_dir = out / 'native_output/eval/lewam_policy' / policy
    videos = {p.name: {'sha256': file_sha256(p), 'bytes': p.stat().st_size} for p in video_dir.glob('*.mp4')}
    if len(videos) != 30:
        raise ValueError('Missing native recordings')
    outcome = {'status': 'passed', 'protocol': 'controlled_episode_noise_v1', 'snapshot': args.snapshot,
        'policy': policy, 'checkpoint_sha256': expected, 'flow_seed': args.flow_seed,
        'process_seed': process_seed, 'constructor_seeds': list(range(process_seed, process_seed+30)),
        'episodes': 30, 'episode_ids': [r['episode_id'] for r in records], 'successes': sum(result['episode_successes']),
        'episode_successes': result['episode_successes'], 'initial': initial, 'world_steps': len(actions),
        'split_sha256': split['sha256'], 'allowlist_sha256': content_hash(records),
        'trace_sha256': file_sha256(out / 'traces.npz'), 'noise_trace_sha256': file_sha256(out / 'noise_trace.json'),
        'video_dir': str(video_dir), 'videos': videos, 'test_evaluated': False, 'pretraining_overlap': True,
        'hardware': {'nvidia_smi': subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,name,driver_version', '--format=csv,noheader'], text=True).strip(),
            'torch_threads': torch.get_num_threads(), 'torch_interop_threads': torch.get_num_interop_threads(),
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(), 'tf32': False},
        'source_sha256': {'sidecar': file_sha256(Path(__file__)),
            'policy': file_sha256(ROOT / 'lewam/eval/policy.py'),
            'native_evaluator': file_sha256(ROOT / 'scripts/eval_lewam.py'),
            'task_definition': file_sha256(Path(inspect.getsourcefile(type(created[0].env))))}}
    atomic_json(out / 'outcome.json', outcome)
    print(json.dumps({'status': 'passed', 'snapshot': args.snapshot, 'seed': args.flow_seed,
        'successes': outcome['successes'], 'episodes': 30}), flush=True)


if __name__ == '__main__':
    main()
