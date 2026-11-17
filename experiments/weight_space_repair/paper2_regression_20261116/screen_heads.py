"""Attention-head screen against grasp distance (SCREEN_RULE.md; dev starts only; local, $0).

Usage (from lewam/, native runtime, PYTHONPATH=.:experiments/weight_space_repair, MUJOCO_GL=egl):
  screen_heads.py OUT_DIR FIRST LAST SPEC [SPEC ...]
SPEC is 'base' or a '+'-joined list of 'b{block}h{head}x{scale}', e.g. 'b3h1x2' or 'b3h1x3+b2h0x0'.
Each (spec, dev start) episode runs once; failures recorded, never rerun. Results append to OUT_DIR/rows.jsonl.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from collect_dev import ENV_BASE, FLOW_BASE, HORIZON, N_DEV, sources  # noqa: E402

HEAD_DIM = 48


def parse(spec):
    if spec == 'base':
        return []
    out = []
    for part in spec.split('+'):
        b, rest = part[1:].split('h'); h, s = rest.split('x')
        out.append((int(b), int(h), float(s)))
    return out


def apply_spec(state, spec):
    """Return a copy of the relevant tensors with head columns scaled."""
    edits = {}
    for b, h, s in parse(spec):
        name = f'blocks.{b}.out_action.weight'
        w = edits.get(name, state[name].clone())
        w[:, HEAD_DIM * h:HEAD_DIM * (h + 1)] *= s
        edits[name] = w
    return edits


def main(out, first, last, *specs):
    first, last = int(first), int(last)
    if not (0 <= first <= last < N_DEV):
        raise ValueError('dev indices are 0-127')
    import h5py
    import torch
    from lewam.eval.policy import LeWAMPolicy
    from lewam.models.lewam import build_model
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from weight_space_repair.native import configure, digest, pixels_info, policy_env, prepare_start
    from weight_space_repair.wsp_io import atomic_json
    from weight_space_repair.wsp_store import PatchLimits, WeightStore
    configure()
    contract, rich, _ = sources()
    cfg = json.loads(Path(contract['config']).read_text())
    with h5py.File(contract['dataset']) as h:
        metadata = json.loads(h['data'].attrs['env_args'])
    store = WeightStore(rich['checkpoint'], expected_sha256=rich['checkpoint_sha256'], editable=contract['support'],
                        limits=PatchLimits(**contract['limits']))
    base = {k: store.load(k) for k in store.names}
    model = build_model(cfg).cuda().eval().requires_grad_(False)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    starts = out.parent / 'dev_starts'
    for spec in specs:
        edits = apply_spec(base, spec)
        for name, w in edits.items():  # enforce the editors' limits on every screened edit
            store.save_edit(name, w)
        model.load_state_dict({**base, **edits}, strict=True)
        for name in edits:
            store.drop_edit(name)
        for i in range(first, last + 1):
            ep = out / spec / f'{i:03d}'
            if ep.exists():
                continue
            sdir = starts / f'{i:03d}'
            if not (sdir / 'case.json').exists():
                try:
                    prepare_start(metadata, ENV_BASE + i, FLOW_BASE + i, HORIZON, sdir)
                except FileExistsError:
                    for _ in range(600):
                        if (sdir / 'case.json').exists():
                            break
                        time.sleep(1)
            case = json.loads((sdir / 'case.json').read_text())
            ep.mkdir(parents=True)
            runtime = SquareRuntime(metadata, seed=case['environment_seed'])
            row = dict(spec=spec, index=i)
            try:
                env, m = runtime.env.env, runtime.env.env.sim.model
                handle = m.site_name2id('SquareNut_handle_site'); nut = m.body_name2id('SquareNut_main')
                site = env.robots[0].eef_site_id
                site = site['right'] if isinstance(site, dict) else site
                policy = LeWAMPolicy(model, cfg, frameskip=5, action_dim=7, num_exec_actions=2, flow_seed=case['flow_seed'])
                policy_env(policy)
                image = runtime.reset((sdir / 'model.xml').read_text(), np.load(sdir / 'state.npy'),
                                      seed=case['environment_seed'])
                if digest(image) != case['rgb_sha256']:
                    raise ValueError('reset RGB differs from the locked start')
                z0 = float(env.sim.data.body_xpos[nut][2])
                dists, first_close, lifted, success, t0 = [], None, False, False, time.monotonic()
                with torch.inference_mode():
                    for step in range(case['horizon']):
                        if time.monotonic() - t0 > contract['episode_seconds']:
                            raise TimeoutError('wall-time cap')
                        d = float(np.linalg.norm(env.sim.data.site_xpos[site] - env.sim.data.site_xpos[handle]))
                        dists.append(d)
                        command = np.clip(policy.get_action(pixels_info(policy, image))[0], -1, 1).astype(np.float32)
                        if first_close is None and command[6] > 0:
                            first_close = step
                        image, success = runtime.step(command)
                        lifted |= float(env.sim.data.body_xpos[nut][2]) > z0 + 0.02
                        if success:
                            break
                row.update(success=bool(success), lifted=bool(lifted), steps=len(dists), first_close=first_close,
                           dist_at_close=dists[first_close] if first_close is not None else min(dists),
                           min_dist=min(dists))
            except Exception as exc:  # recorded, never rerun
                row.update(success=None, error=f'{type(exc).__name__}: {exc}')
            finally:
                runtime.close()
            atomic_json(ep / 'outcome.json', row)
            with (out / 'rows.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
