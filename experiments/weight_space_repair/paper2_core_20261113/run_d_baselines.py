"""P2 prerequisite: one frozen-source baseline rollout per D start and source (64 local episodes).

Authorized by the user on 2026-11-13 ("yes run both local robot runs at no cost").
Zero paid spend, no API, no training, no retry. Uses ``native.rollout``, the same
episode function the E/F feedback service calls, so practice baselines are
replayable inside the sessions. Writes a FeedbackBackend-compatible practice
catalog and applies the frozen subset rule from CORE_PROTOCOL.json: per source,
the two lowest-index failures and two lowest-index successes.

Usage: run_d_baselines.py OUTPUT_DIR TERMINAL_RECEIPT
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from lewam.models.lewam import build_model
from lewam.rich_supervision.square_runtime import SquareRuntime
from weight_space_repair.checkpoints import load_state_dict, sha256_file
from weight_space_repair.native import configure, digest, prepare_start, rollout
from weight_space_repair.research_partitions import validate_registry
from weight_space_repair.wsp_io import atomic_json

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ART = REPO.parent / 'artifacts/research_v2'
CHECKPOINTS = dict(original=(ART / 'preflight_inputs/lewam_best.pt',
                             '9a4b1e2971ef'),
                   rich=(ART / 'weight_space_repair_retrain_20261108_v2/lewam_pass5.pt', '8c48940543f5'))
CONFIG = ART / 'preflight_inputs/lewam_config.json'
DATASET = REPO.parent / 'artifacts/square/source/demo_v15.hdf5'
REGISTRY = REPO / 'experiments/weight_space_repair/three_stage_execution_20261113/PARTITIONS.json'
MAX_EPISODES, EPISODE_SECONDS, TOTAL_SECONDS = 64, 180, 4 * 3600


def subset_rule(rows):
    """Frozen before E/F: per source, two lowest-index failures and two lowest-index successes."""
    chosen = {}
    for source in sorted({r['source'] for r in rows}):
        own = sorted((r for r in rows if r['source'] == source), key=lambda r: r['index'])
        fails = [r['index'] for r in own if not r['success']][:2]
        wins = [r['index'] for r in own if r['success']][:2]
        chosen[source] = dict(failures=fails, successes=wins, complete=len(fails) == 2 and len(wins) == 2)
    return chosen


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    hashes = {str(p): sha256_file(p) for p in [CONFIG, DATASET, REGISTRY, Path(__file__).resolve()]
              + [p for p, _ in CHECKPOINTS.values()]}
    for source, (path, prefix) in CHECKPOINTS.items():
        if not hashes[str(path)].startswith(prefix):
            raise ValueError(f'{source} checkpoint hash differs')
    planned = json.loads(REGISTRY.read_text())['records']
    old_cases = [p for p in sorted(ART.rglob('case.json'))
                 if output not in p.parents]
    old = []
    for p in old_cases:
        try:
            row = json.loads(p.read_text())
        except (ValueError, OSError):
            continue
        if 'state_sha256' in row and 'environment_seed' in row:
            old.append(row)
    # H starts were generated from the registry, so exclude only non-registry seeds from the seed check.
    registry_seeds = {r['environment_seed'] for r in planned}
    validate_registry(planned, [r['environment_seed'] for r in old if r['environment_seed'] not in registry_seeds])
    atomic_json(output / 'intent.json', dict(authorization='User 2026-11-13: "yes run both local robot runs at no cost"',
        scope='D partition baseline: 32 starts x 2 frozen sources, one episode each', maximum_episodes=MAX_EPISODES,
        episode_seconds=EPISODE_SECONDS, paid_usd=0, api_calls=0, retries=0, hashes=hashes))
    started = time.monotonic()
    episodes = 0
    rows = []
    try:
        with h5py.File(DATASET) as h:
            metadata = json.loads(h['data'].attrs['env_args'])
            excluded = {digest(np.asarray(d['states'][0], dtype=np.float64)) for d in h['data'].values()}
        excluded |= {r['state_sha256'] for r in old}
        cases = []
        for r in planned:
            if r['partition'] != 'D':
                continue
            start = output / 'starts' / f'{r["index"]:03d}'
            case = prepare_start(metadata, r['environment_seed'], r['flow_seed'], r['horizon'], start)
            if case['state_sha256'] in excluded:
                raise ValueError('D start duplicates an exposed or demonstration state; no replacement')
            excluded.add(case['state_sha256'])
            cases.append(dict(case=case, index=r['index'], start=start))
        catalog = {f'D{c["index"]:03d}': dict(partition='practice', kind='rollout', case=c['case'],
            state=str(c['start'] / 'state.npy'), xml=str(c['start'] / 'model.xml'),
            state_file_sha256=sha256_file(c['start'] / 'state.npy'),
            xml_file_sha256=sha256_file(c['start'] / 'model.xml'), research_partition='D', index=c['index'])
            for c in cases}
        atomic_json(output / 'practice_catalog_private.json', catalog)
        atomic_json(output / 'split_lock.json', dict(starts=len(cases), all_locked_before_policy_inference=True,
                                                     catalog_sha256=sha256_file(output / 'practice_catalog_private.json')))
        cfg = json.loads(CONFIG.read_text())
        for source, (path, _) in CHECKPOINTS.items():
            state_dict = load_state_dict(path)
            model = build_model(cfg).cuda().eval().requires_grad_(False)
            model.load_state_dict(state_dict, strict=True)
            for c in cases:
                if episodes >= MAX_EPISODES or time.monotonic() - started > TOTAL_SECONDS:
                    raise TimeoutError('scope cap reached; no retry')
                runtime = SquareRuntime(metadata, seed=c['case']['environment_seed'])
                try:
                    result = rollout(model, cfg, runtime, (c['start'] / 'model.xml').read_text(),
                                     np.load(c['start'] / 'state.npy'), c['case'],
                                     output / 'episodes' / source / f'D{c["index"]:03d}',
                                     maximum_seconds=EPISODE_SECONDS)
                finally:
                    runtime.close()
                episodes += 1
                row = dict(source=source, index=c['index'], case_id=f'D{c["index"]:03d}', success=result['success'],
                           steps=result['steps'], trace_sha256=result['trace_sha256'])
                rows.append(row)
                atomic_json(output / 'rows.json', rows)
                print(json.dumps(dict(**row, episodes=episodes, seconds=round(time.monotonic() - started))), flush=True)
            if not all(torch.equal(v.cpu(), state_dict[k]) for k, v in model.state_dict().items()):
                raise ValueError('weights changed during baseline rollouts')
            del model
            torch.cuda.empty_cache()
        subset = subset_rule(rows)
        summary = {s: dict(successes=sum(r['success'] for r in rows if r['source'] == s),
                           episodes=sum(r['source'] == s for r in rows)) for s in CHECKPOINTS}
        result = dict(status='complete_d_baselines', episodes=episodes, summary=summary, practice_subset=subset,
                      seconds=time.monotonic() - started, api_calls=0, paid_usd=0,
                      rows_sha256=sha256_file(output / 'rows.json'))
        atomic_json(output / 'completion.json', result)
        return result
    except BaseException as exc:
        atomic_json(output / 'failure.json', dict(status='incomplete_no_retry', error=f'{type(exc).__name__}: {exc}',
                                                  episodes=episodes))
        raise


if __name__ == '__main__':
    try:
        configure()
        r = run(sys.argv[1])
        atomic_json(Path(sys.argv[2]), dict(status=r['status'], exit_code=0, pid=os.getpid()))
    except BaseException as exc:
        atomic_json(Path(sys.argv[2]), dict(status='stopped_no_retry', exit_code=1, pid=os.getpid(),
                                            error=f'{type(exc).__name__}: {exc}'))
        raise
