"""Dev-only collection for regression repair (REGRESSION_REPAIR_PLAN.md; local, $0).

The acting policy (rich, optionally with a patch) runs native closed-loop episodes on dev starts. An original-checkpoint
shadow policy receives the same frames in lockstep; its replans happen on the same steps and only its history latents
are kept (its actions are discarded). Per episode we save, per replan: acting z/pad/noise/chunk and shadow z/pad.

Usage (from lewam/, native runtime, PYTHONPATH=.:experiments/weight_space_repair, MUJOCO_GL=egl):
  collect_dev.py OUT_DIR FIRST LAST [--patch PATCH_DIR] [--label LABEL]
Dev seeds only: env 814160000+i, flow 914160000+i, i in [0, 127]. Each episode once; failures recorded, never rerun.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / 'paper2_core_20261113'
ENV_BASE, FLOW_BASE, N_DEV, HORIZON = 814160000, 914160000, 128, 400


def sources():
    contract = json.loads((CORE / 'PANEL_K_EVAL_CONTRACT_stage1.json').read_text())
    by = {e['label']: e for e in contract['endpoints']}
    return contract, by['A_rich'], by['A_original']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('first', type=int); ap.add_argument('last', type=int)
    ap.add_argument('--patch'); ap.add_argument('--label', default='rich')
    args = ap.parse_args()
    if not (0 <= args.first <= args.last < N_DEV):
        raise ValueError('dev indices are 0-127')
    import h5py
    import torch
    from lewam.eval.policy import LeWAMPolicy
    from lewam.models.lewam import build_model
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from weight_space_repair.native import CapturePolicy, configure, digest, pixels_info, policy_env, prepare_start
    from weight_space_repair.wsp_io import atomic_json
    from weight_space_repair.wsp_store import PatchLimits, WeightStore

    class ShadowPolicy(LeWAMPolicy):
        def __init__(self, *a, **k):
            super().__init__(*a, **k); self.replans = []

        def _propose(self, info_dict, replan, history, history_pad):
            self.replans.append(dict(step=int(self._step[0]), z=history.detach().cpu().numpy(),
                                     pad=history_pad.cpu().numpy()))
            return torch.zeros(len(replan), self.num_exec_actions, self.model.action_raw_dim, device=self.device)

    configure()
    contract, rich, orig = sources()
    cfg = json.loads(Path(contract['config']).read_text())
    with h5py.File(contract['dataset']) as h:
        metadata = json.loads(h['data'].attrs['env_args'])

    def load(spec, patch=None):
        store = WeightStore(spec['checkpoint'], expected_sha256=spec['checkpoint_sha256'], editable=contract['support'],
                            limits=PatchLimits(**contract['limits']))
        if patch:
            store.import_patch(Path(patch))
        model = build_model(cfg).cuda().eval().requires_grad_(False)
        model.load_state_dict({k: store.load(k) for k in store.names}, strict=True)
        return model

    acting, shadow_model = load(rich, args.patch), load(orig)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    starts = Path(str(out).rsplit('/', 1)[0]) / 'dev_starts'
    atomic_json(out / f'intent_{args.first}_{args.last}.json', dict(
        label=args.label, patch=args.patch, first=args.first, last=args.last, seeds='dev only', paid_usd=0,
        started=time.time()))
    for i in range(args.first, args.last + 1):
        ep = out / f'{i:03d}'
        if ep.exists():
            continue  # started before: never rerun
        sdir = starts / f'{i:03d}'
        if not (sdir / 'case.json').exists():
            try:
                prepare_start(metadata, ENV_BASE + i, FLOW_BASE + i, HORIZON, sdir)
            except FileExistsError:  # another collector is preparing the same start; wait for its case.json
                for _ in range(600):
                    if (sdir / 'case.json').exists():
                        break
                    time.sleep(1)
        case = json.loads((sdir / 'case.json').read_text())
        ep.mkdir(parents=True)
        atomic_json(ep / 'intent.json', case)
        runtime = SquareRuntime(metadata, seed=case['environment_seed'])
        row = dict(index=i, label=args.label)
        try:
            policy = CapturePolicy(acting, cfg, frameskip=5, action_dim=7, num_exec_actions=2, flow_seed=case['flow_seed'])
            shadow = ShadowPolicy(shadow_model, cfg, frameskip=5, action_dim=7, num_exec_actions=2,
                                  flow_seed=case['flow_seed'])
            policy_env(policy); policy_env(shadow)
            image = runtime.reset((sdir / 'model.xml').read_text(), np.load(sdir / 'state.npy'),
                                  seed=case['environment_seed'])
            if digest(image) != case['rgb_sha256']:
                raise ValueError('reset RGB differs from the locked start')
            success, steps, t0 = False, 0, time.monotonic()
            with torch.inference_mode():
                for _ in range(case['horizon']):
                    if time.monotonic() - t0 > contract['episode_seconds']:
                        raise TimeoutError('wall-time cap')
                    command = np.clip(policy.get_action(pixels_info(policy, image))[0], -1, 1).astype(np.float32)
                    shadow.get_action(pixels_info(shadow, image))
                    image, success = runtime.step(command); steps += 1
                    if success:
                        break
            if [r['step'] for r in policy.replans] != [r['step'] for r in shadow.replans]:
                raise ValueError('shadow replans out of lockstep')
            np.savez_compressed(ep / 'replans.npz', **{
                'z': np.concatenate([r['z'] for r in policy.replans]),
                'pad': np.concatenate([r['pad'] for r in policy.replans]),
                'noise': np.concatenate([r['noise'] for r in policy.replans]),
                'chunk': np.concatenate([r['chunk'] for r in policy.replans]),
                'z_orig': np.concatenate([r['z'] for r in shadow.replans]),
                'pad_orig': np.concatenate([r['pad'] for r in shadow.replans]),
                'step': np.array([r['step'] for r in policy.replans])})
            row.update(success=bool(success), steps=steps, replans=len(policy.replans))
        except Exception as exc:  # recorded, never rerun
            row.update(success=None, error=f'{type(exc).__name__}: {exc}')
        finally:
            runtime.close()
        atomic_json(ep / 'outcome.json', row)
        with (out / 'rows.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    sys.exit(main())
