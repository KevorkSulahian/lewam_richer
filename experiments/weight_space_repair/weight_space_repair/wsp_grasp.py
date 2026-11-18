"""Grasp-stage feedback for the Paper 2 grasp sessions (G). New module; historical feedback modules stay unchanged.

Adds three per-episode measures to every rollout outcome, reconstructed from the saved simulator states of that
episode (no extra actions or model inference):
  lifted                 the nut rose more than 2 cm above its start height at some point
  close_distance_cm      distance from the end-effector site to SquareNut_handle_site when the policy first commanded
                         the gripper to close (action[6] > 0); if it never closed, its minimum distance
  min_handle_distance_cm minimum end-effector-to-handle distance over the episode
and renders paired rollout feedback whose mandatory part includes them, plus a held-out summary that reveals only
outcomes and these measures (no traces, no geometry samples, no paths).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .checkpoints import sha256_file
from .wsp_feedback import FeedbackBackend
from .wsp_io import atomic_json

LIFT_M = 0.02


def grasp_measures(trace_path, catalog_row, metadata):
    from lewam.rich_supervision.square_runtime import SquareRuntime
    runtime = SquareRuntime(metadata, seed=catalog_row['case']['environment_seed'])
    try:
        runtime.reset(Path(catalog_row['xml']).read_text(), np.load(catalog_row['state']),
                      seed=catalog_row['case']['environment_seed'])
        env, model = runtime.env.env, runtime.env.env.sim.model
        handle, nut = model.site_name2id('SquareNut_handle_site'), model.body_name2id('SquareNut_main')
        site = env.robots[0].eef_site_id
        site = site['right'] if isinstance(site, dict) else site
        with np.load(trace_path) as trace:
            states, actions = trace['states'], trace['actions']
            final = trace['final_state']
        z0 = None
        dist, heights = [], []
        for s in np.concatenate([states, final[None]]):
            runtime.restore(s)
            dist.append(float(np.linalg.norm(env.sim.data.site_xpos[site] - env.sim.data.site_xpos[handle])))
            heights.append(float(env.sim.data.body_xpos[nut][2]))
            z0 = heights[0] if z0 is None else z0
        dist = np.array(dist)
        closes = np.flatnonzero(np.asarray(actions)[:, 6] > 0)
        first = int(closes[0]) if len(closes) else None
        return dict(lifted=bool(max(heights) > z0 + LIFT_M),
                    close_distance_cm=round(100 * float(dist[first] if first is not None else dist.min()), 2),
                    first_close_action=first, min_handle_distance_cm=round(100 * float(dist.min()), 2))
    finally:
        runtime.close()


class GraspFeedbackBackend(FeedbackBackend):
    def __call__(self, request):
        compact = super().__call__(request)
        if request['kind'] != 'rollout':
            return compact
        import h5py
        with h5py.File(self.dataset) as h:
            metadata = json.loads(h['data'].attrs['env_args'])
        directory = sorted(self.output.glob('request_*'))[-1]
        for case_id, models in compact.items():
            for label, entry in models.items():
                path = directory / f'{case_id}_{label}' / 'trace.npz'
                if sha256_file(path) != entry['trace_sha256']:
                    raise ValueError('trace changed before grasp measurement')
                entry.update(grasp_measures(path, self.catalog[case_id], metadata))
        atomic_json(directory / 'feedback_grasp.json', compact)
        return compact


def _paired(rows):
    o = [r['models']['original'] for r in rows]; e = [r['models']['edited'] for r in rows]
    return dict(cases=len(rows), original_successes=sum(x['native_success'] for x in o),
                edited_successes=sum(x['native_success'] for x in e),
                repairs=sum((not a['native_success']) and b['native_success'] for a, b in zip(o, e)),
                regressions=sum(a['native_success'] and not b['native_success'] for a, b in zip(o, e)),
                original_lifted=sum(x['lifted'] for x in o), edited_lifted=sum(x['lifted'] for x in e),
                original_close_distance_cm_median=float(np.median([x['close_distance_cm'] for x in o])),
                edited_close_distance_cm_median=float(np.median([x['close_distance_cm'] for x in e])))


MANDATORY = ('native_success', 'steps', 'lifted', 'close_distance_cm', 'min_handle_distance_cm')


def render_grasp_rollout_feedback(request, result, *, candidate_sha256, maximum_characters):
    ids = request['case_ids']
    if request.get('kind') != 'rollout' or not ids or set(result) != set(ids):
        raise ValueError('result must cover every requested rollout case exactly once')
    models = ['original', 'edited'] if request['model'] == 'both' else [request['model']]
    rows = []
    for case in ids:
        if set(result[case]) != set(models):
            raise ValueError('missing requested policy outcome')
        rows.append(dict(case_id=case, models={m: {k: result[case][m][k] for k in MANDATORY}
                                               | dict(trace_result_array=result[case][m].get('trace_result_array'))
                                               for m in models}))
    payload = dict(status='complete_rollout_outcomes', candidate_sha256=candidate_sha256, request=request,
                   paired_summary=_paired(rows) if request['model'] == 'both' else None, outcomes=rows,
                   detail_policy='All native outcomes and grasp measures retained; geometry details may be omitted')
    compact = json.dumps(payload, sort_keys=True, allow_nan=False)
    if len(compact) > maximum_characters:
        raise ValueError('mandatory outcome summary exceeds cap; never silently truncate')
    detailed = json.dumps({**payload, 'details': result}, sort_keys=True, allow_nan=False)
    return detailed if len(detailed) <= maximum_characters else compact


def render_heldout_feedback(check_index, case_ids, result, *, candidate_sha256):
    """Outcomes and grasp measures only; held-out states are never identified beyond an opaque index."""
    rows = [dict(case=f'heldout_{check_index}_{k}',
                 models={m: {k2: result[c][m][k2] for k2 in MANDATORY} for m in ('original', 'edited')})
            for k, c in enumerate(case_ids)]
    return json.dumps(dict(status='heldout_check_complete', check=check_index, candidate_sha256=candidate_sha256,
                           paired_summary=_paired(rows), outcomes=rows,
                           note='Held-out starts are fixed by the harness; you cannot choose or inspect them.'),
                      sort_keys=True, allow_nan=False)
