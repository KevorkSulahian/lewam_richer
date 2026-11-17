"""How do never-lifted failures fail? Gripper-to-handle distance from saved traces (local, $0, no new rollouts).

For each episode of one endpoint, every saved pre-action state is restored and the distance from the end-effector site
to SquareNut_handle_site is read. Features: minimum distance, distance at the first gripper-close command
(action[6] > 0), first close step, fraction of steps commanding close. Grouped by failure_modes.json class.

Usage (from lewam/, native runtime): grasp_detail.py FAILURE_MODES_JSON EVAL_DIR ENDPOINT OUT_JSON
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / 'paper2_core_20261113'


def main(modes_json, eval_dir, label, out):
    import h5py
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from weight_space_repair.wsp_io import atomic_json
    eval_dir = Path(eval_dir)
    eps = json.loads(Path(modes_json).read_text())['endpoints'][f'{eval_dir.name}:{label}']['episodes']
    stage1 = json.loads((CORE / 'PANEL_K_EVAL_CONTRACT_stage1.json').read_text())
    with h5py.File(stage1['dataset']) as h:
        metadata = json.loads(h['data'].attrs['env_args'])
    rt = SquareRuntime(metadata, seed=0)
    env, model = rt.env.env, rt.env.env.sim.model
    handle = model.site_name2id('SquareNut_handle_site')
    site = env.robots[0].eef_site_id
    site = site['right'] if isinstance(site, dict) else site
    rows = {}
    try:
        for i, e in eps.items():
            sd = eval_dir / 'starts' / f'{int(i):03d}'
            rt.reset((sd / 'model.xml').read_text(), np.load(sd / 'state.npy'))
            with np.load(eval_dir / 'episodes' / label / f'{int(i):03d}' / 'trace.npz') as d:
                states, actions = d['states'], d['actions']
            dist = []
            for s in states:
                rt.restore(s)
                dist.append(float(np.linalg.norm(env.sim.data.site_xpos[site] - env.sim.data.site_xpos[handle])))
            dist = np.array(dist)
            closes = np.where(actions[:, 6] > 0)[0]
            first = int(closes[0]) if len(closes) else None
            rows[i] = dict(mode=e['mode'], min_dist=float(dist.min()), first_close=first,
                           dist_at_close=float(dist[first]) if first is not None else None,
                           close_frac=float(len(closes) / len(actions)))
    finally:
        rt.close()
    summary = {}
    for mode in sorted({r['mode'] for r in rows.values()}):
        rs = [r for r in rows.values() if r['mode'] == mode]
        md = np.array([r['min_dist'] for r in rs]); dc = np.array([r['dist_at_close'] for r in rs if r['dist_at_close'] is not None])
        summary[mode] = dict(n=len(rs), min_dist_median=float(np.median(md)), min_dist_iqr=np.percentile(md, [25, 75]).tolist(),
                             never_closed=sum(r['first_close'] is None for r in rs),
                             dist_at_close_median=float(np.median(dc)) if len(dc) else None,
                             dist_at_close_iqr=np.percentile(dc, [25, 75]).tolist() if len(dc) else None)
        print(mode, json.dumps(summary[mode]), flush=True)
    atomic_json(Path(out), dict(endpoint=f'{eval_dir.name}:{label}', summary=summary, episodes=rows))


if __name__ == '__main__':
    main(*sys.argv[1:5])
