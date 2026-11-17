"""Is there one dominant, measurable failure mechanism? (Mirani-style check; local, $0, saved traces only.)

For every episode of the listed unedited endpoints, each saved pre-action simulator state is restored (no policy, no
new rollouts) and the nut/peg/end-effector geometry is read. Episode features: whether and when the nut was lifted,
maximum nut height, final nut tilt, nut-peg horizontal distance (final and minimum while lifted), whether the nut is
still held at the end. Failures are then put in one of five mutually exclusive classes (thresholds fixed here, before
looking at any class counts):
  no_lift          nut never rose more than 2 cm above its start height
  tipped           final nut tilt > 30 degrees (checked before the classes below)
  dropped          lifted, but at the end the nut is not held (> 6 cm from the gripper) and not over the peg
  held_misaligned  at the end the nut is held but its centre is > 2 cm horizontally from the peg axis
  over_peg         at the end the nut centre is within 2 cm of the peg axis but the task is not complete
Successes get the same features so continuous measures can be compared between outcomes.

Usage (from lewam/, native runtime, PYTHONPATH=.:experiments/weight_space_repair):
  failure_modes.py OUT_JSON EVAL_DIR:ENDPOINT[:FIRST:LAST] [EVAL_DIR:ENDPOINT ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / 'paper2_core_20261113'
LIFT, TILT_DEG, HOLD, ALIGN = 0.02, 30.0, 0.06, 0.02


def geometry(runtime):
    env = runtime.env.env
    sim, model = env.sim, env.sim.model
    nut, peg = model.body_name2id('SquareNut_main'), model.body_name2id('peg1')
    site = env.robots[0].eef_site_id
    site = site['right'] if isinstance(site, dict) else site
    rn = sim.data.body_xmat[nut].reshape(3, 3)
    return (sim.data.body_xpos[nut].copy(), sim.data.body_xpos[peg].copy(), sim.data.site_xpos[site].copy(),
            float(np.degrees(np.arccos(np.clip(rn[2, 2], -1, 1)))))


def episode(runtime, trace, success):
    with np.load(trace) as d:
        states = np.concatenate([d['states'], d['final_state'][None]])
    rows = []
    for s in states:
        runtime.restore(s)
        rows.append(geometry(runtime))
    nut = np.array([r[0] for r in rows]); peg = rows[0][1]; eef = np.array([r[2] for r in rows])
    tilt = np.array([r[3] for r in rows])
    z0 = nut[0, 2]
    lifted = nut[:, 2] > z0 + LIFT
    xy = np.linalg.norm(nut[:, :2] - peg[:2], axis=1)
    held = np.linalg.norm(nut - eef, axis=1) < HOLD
    f = dict(success=bool(success), steps=len(states) - 1, ever_lifted=bool(lifted.any()),
             first_lift=int(np.argmax(lifted)) if lifted.any() else None, max_height=float(nut[:, 2].max() - z0),
             final_tilt=float(tilt[-1]), max_tilt=float(tilt.max()), final_xy=float(xy[-1]),
             min_xy_lifted=float(xy[lifted].min()) if lifted.any() else None, held_end=bool(held[-1]))
    if success:
        f['mode'] = 'success'
    elif not lifted.any():
        f['mode'] = 'no_lift'
    elif tilt[-1] > TILT_DEG:
        f['mode'] = 'tipped'
    elif xy[-1] <= ALIGN:
        f['mode'] = 'over_peg'
    elif not held[-1]:
        f['mode'] = 'dropped'
    else:
        f['mode'] = 'held_misaligned'
    return f


def main(out, *specs):
    import h5py
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from weight_space_repair.wsp_io import atomic_json
    stage1 = json.loads((CORE / 'PANEL_K_EVAL_CONTRACT_stage1.json').read_text())
    with h5py.File(stage1['dataset']) as h:
        metadata = json.loads(h['data'].attrs['env_args'])
    runtime = SquareRuntime(metadata, seed=0)
    result = dict(thresholds=dict(lift_m=LIFT, tilt_deg=TILT_DEG, hold_m=HOLD, align_m=ALIGN), endpoints={})
    try:
        for spec in specs:
            parts = spec.split(':')
            eval_dir, label = Path(parts[0]), parts[1]
            first, last = (int(parts[2]), int(parts[3])) if len(parts) == 4 else (0, 10 ** 9)
            rows = {}
            for line in (eval_dir / 'rows.jsonl').read_text().splitlines():
                r = json.loads(line)
                if r['endpoint'] == label and first <= r['index'] <= last and r['success'] is not None:
                    rows[r['index']] = r['success']
            eps = {}
            for i, ok in sorted(rows.items()):
                sd = eval_dir / 'starts' / f'{i:03d}'
                runtime.reset((sd / 'model.xml').read_text(), np.load(sd / 'state.npy'))
                eps[i] = episode(runtime, eval_dir / 'episodes' / label / f'{i:03d}' / 'trace.npz', ok)
            counts = {}
            for e in eps.values():
                counts[e['mode']] = counts.get(e['mode'], 0) + 1
            result['endpoints'][f'{eval_dir.name}:{label}'] = dict(n=len(eps), counts=counts, episodes=eps)
            print(eval_dir.name, label, len(eps), counts, flush=True)
    finally:
        runtime.close()
    atomic_json(Path(out), result)


if __name__ == '__main__':
    main(*sys.argv[1:])
