"""Fit-only saved-data audit; no model, simulator, fitting or sealed scoring."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    assert not a.output.exists(), 'Preserve existing audit outputs'
    root = a.artifacts
    inv_path = root / 'action_history_native_v1/inventory.json'
    split_path = root / 'information_cache_output_v1/split.json'
    inv = json.loads(inv_path.read_text())
    split = json.loads(split_path.read_text())
    fit = set(split['partitions']['fit'])
    assert fit.isdisjoint(split['partitions']['development'])
    assert fit.isdisjoint(split['partitions']['audit'])
    cases = [r for r in inv if r['source'] == 'corrective']
    assert len({r['case_id'] for r in cases}) == len(cases) == 113
    assert all(r['episode_id'] in fit for r in inv)
    rows, schemas, hashes = [], Counter(), {}
    frame_keys = Counter()
    config_path = root / 'information_cache_inputs_v1/lewam_config.json'
    std = np.asarray(json.loads(config_path.read_text())['action_std'])
    for r in cases:
        path = root / 'information_cache_inputs_v1' / (r['case_id'] + '.npz')
        digest = sha(path)
        assert digest == r['trace_sha256']
        hashes[r['case_id']] = digest
        with np.load(path, allow_pickle=False) as z:
            schemas[','.join(sorted(z.files))] += 1
            actions, states, post = z['actions'], z['states'], z['post_states']
            pixels, success = z['pixels'], z['success']
            start, end = r['first_start'], r['last_start_exclusive']
            assert end == len(actions) and end-start == r['starts']
            assert len(states) == len(post) == len(success) == end
            assert len(pixels) == end+1 and actions.shape[1] == 7
            assert all(np.isfinite(x).all() for x in (actions, states, post))
            assert np.max(np.abs(actions)) <= 1.00001
            assert np.allclose(post[:-1], states[1:], atol=1e-10, rtol=0)
            for t in range(start, end):
                frame_keys[hashlib.sha256(pixels[t].tobytes()).hexdigest()] += 1
            onset = float(np.mean(((actions[start]-actions[start-1])/std)**2))
            tail = np.flatnonzero(success[start:])
            rows.append(dict(**r, continuation_steps=end-start,
                             first_success_offset=int(tail[0]) if len(tail) else None,
                             onset_normalized_action_mse=onset,
                             post_success_actions=int(end-start-tail[0]-1) if len(tail) else None))
    labels_path = root / 'corrected_label_evidence_v2/labels.npz'
    cache_path = root / 'information_cache_output_v1/corrective_action.npz'
    with np.load(labels_path, allow_pickle=False) as z:
        take = z['partitions'] == 'fit'
        label_rows = list(zip(z['case_ids'][take], z['steps'][take], z['stage'][take]))
    labels = {(str(c), int(t)): int(s) for c, t, s in label_rows}
    assert len(labels) == len(label_rows)
    by_case = {r['case_id']: r for r in cases}
    with np.load(cache_path, allow_pickle=False) as z:
        select = np.flatnonzero(z['partitions'] == 'fit')
        ids, steps, eps = z['case_ids'][select], z['steps'][select], z['episode_ids'][select]
        keep = np.array([int(t) >= by_case[str(c)]['first_start'] for c,t in zip(ids,steps)])
        select = select[keep]
        ids, steps, eps = ids[keep], steps[keep], eps[keep]
        stage = np.array([labels[(str(c),int(t))] for c,t in zip(ids,steps)])
        features = z['keypoint_maps'][select].astype(np.float64)
        actions = z['targets'][select].astype(np.float64) / std
        assert all(str(e) in fit for e in eps)
    # Descriptive nearest neighbours, no trained readout. Cross-episode and
    # same physical-stage only; proximity is not perceptual equivalence.
    distances = np.maximum(0, (features*features).sum(1)[:,None]
                           +(features*features).sum(1)[None,:]-2*features@features.T)/features.shape[1]
    allowed = (eps[:,None] != eps[None,:]) & (stage[:,None] == stage[None,:])
    distances[~allowed] = np.inf
    pairs = []
    for i in range(len(ids)):
        j = int(np.argmin(distances[i]))
        if not np.isfinite(distances[i,j]):
            continue
        pairs.append(dict(case=str(ids[i]), step=int(steps[i]), stage=int(stage[i]),
                          neighbor_case=str(ids[j]), neighbor_step=int(steps[j]),
                          feature_mse=float(distances[i,j]),
                          normalized_action_mse=float(np.mean((actions[i]-actions[j])**2))))
    counts = Counter(int(x) for x in stage)
    lengths = np.array([r['continuation_steps'] for r in rows])
    episode_counts = Counter(r['episode_id'] for r in rows)
    result = dict(scope='All 113 fit correction traces; cached fit-only post-takeover stage/feature subset',
                  traces=len(rows), episodes=len(episode_counts), starts=int(lengths.sum()),
                  joint_success_traces=sum(r['joint_success'] for r in rows),
                  progress_only_traces=sum(not r['joint_success'] for r in rows),
                  schemas=dict(schemas), takeover_counts=dict(Counter(r['first_start'] for r in rows)),
                  traces_per_episode=dict(Counter(episode_counts.values())),
                  continuation_quantiles=dict(zip(['min','q25','median','q75','max'],np.quantile(lengths,[0,.25,.5,.75,1]).tolist())),
                  exact_current_rgb_unique=len(frame_keys), exact_current_rgb_duplicate_excess=int(lengths.sum()-len(frame_keys)),
                  sampled_post_takeover_rows=len(ids), sampled_episodes=len(set(eps)),
                  sampled_stage_counts=dict(counts), nearest_neighbor_rows=len(pairs),
                  nearest_neighbor_action_mse_median=float(np.median([r['normalized_action_mse'] for r in pairs])),
                  nearest_neighbor_feature_mse_median=float(np.median([r['feature_mse'] for r in pairs])),
                  onset_action_mse_median=float(np.median([r['onset_normalized_action_mse'] for r in rows])),
                  traces_with_native_success=sum(r['first_success_offset'] is not None for r in rows),
                  total_post_first_success_actions=sum(r['post_success_actions'] or 0 for r in rows),
                  paired_rejected_proposal_fields_present=False,
                  controller_internal_state_fields_present=False,
                  limitations=['No inference, training, simulation or sealed scoring',
                               'Successful progress-controller traces only; not all attempted corrections',
                               'Physical stage is not controller phase; sampled stage counts are not full-corpus counts',
                               'Nearest-neighbor feature distance cannot prove visual ambiguity or impossibility',
                               'No effective sample size or successful solution-mode count inferred from unique frames'])
    provenance = {str(path):sha(path) for path in [inv_path,split_path,config_path,labels_path,cache_path,Path(__file__)]}
    a.output.mkdir(parents=True)
    for name,data in [('summary',result),('traces',rows),('neighbors',pairs),('provenance',dict(files=provenance,trace_sha256=hashes))]:
        tmp = a.output / (name+'.json.tmp')
        tmp.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
        tmp.replace(a.output/(name+'.json'))
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
