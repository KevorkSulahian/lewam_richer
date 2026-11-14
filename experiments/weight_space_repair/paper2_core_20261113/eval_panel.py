"""Independent evaluation panel for Paper 2 endpoints (local, zero paid).

Subcommands (from lewam/, native runtime, PYTHONPATH=.:experiments/weight_space_repair):
  freeze OUT_JSON                     write the panel registry (seeds only; no outcomes)
  control SOURCE PATCH OUT_DIR SEED   norm-matched random control (arm B) for one edited endpoint
  run CONTRACT_JSON OUT_DIR           evaluate every frozen endpoint on every panel start
                                      (or on contract['indices'] = [first, last] for a nested stage)

Rules: the panel and the endpoint list are frozen (committed) before any panel outcome
exists. No endpoint is revised after its panel outcomes. Each episode runs once; a failed
episode is recorded as failed and never rerun. If the process stops, a restart only runs
episodes that have never been started, and the restart is recorded.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ART = REPO.parent / 'artifacts/research_v2'
N_STARTS = 300
ENV_BASE, FLOW_BASE = 813120000, 913120000


def freeze(out):
    from weight_space_repair.research_partitions import registry
    planned = {r['environment_seed'] for r in registry()} | {r['flow_seed'] for r in registry()}
    exposed = set()
    for p in ART.rglob('case.json'):
        try:
            row = json.loads(p.read_text())
        except (ValueError, OSError):
            continue
        if isinstance(row, dict) and 'environment_seed' in row:
            exposed.add(row['environment_seed'])
    rows = [dict(index=i, environment_seed=ENV_BASE + i, flow_seed=FLOW_BASE + i, horizon=400) for i in range(N_STARTS)]
    if {r['environment_seed'] for r in rows} & (planned | exposed) or {r['flow_seed'] for r in rows} & planned:
        raise ValueError('panel seed overlaps an existing partition or exposed case')
    q, n = 0.20, N_STARTS
    Path(out).write_text(json.dumps(dict(
        status='frozen_before_any_panel_outcome', name='paper2_panel_K', records=rows,
        shared_by_sources=['original', 'rich'],
        disjoint_from=['H/C/D/V/T registry (813113000-303)', 'historical discovery 811108000-015', 'all saved case.json seeds'],
        power_note=(f'Planning approximation: paired difference 95% half-width about 1.96*sqrt(q/n) = '
                    f'{100 * 1.96 * math.sqrt(q / n):.1f} pp at discordance q={q}, n={n}. Not a completed power analysis.'),
        replaces='T64 stays sealed and unopened; this larger panel follows plan P4 ("freeze a larger independent registry")',
        stopping='fixed n; never extended after outcomes'), indent=1) + '\n')


def selected_cases(cases, contract):
    """Optional nested-stage subset: contract['indices'] = [first, last] inclusive; absent means all starts."""
    if 'indices' not in contract:
        return cases
    first, last = contract['indices']
    return [c for c in cases if first <= c['index'] <= last]


def completion_name(contract):
    return f"completion_{contract['name']}.json" if 'indices' in contract else 'completion.json'


def random_control(source_checkpoint, source_sha, patch, out, seed, support, limits):
    """Arm B: same tensors, same number of changed entries per tensor at random positions, same per-tensor L2."""
    import torch
    from weight_space_repair.wsp_store import PatchLimits, WeightStore
    edit = WeightStore(source_checkpoint, expected_sha256=source_sha, editable=support, limits=PatchLimits(**limits))
    edit.import_patch(Path(patch))
    control = WeightStore(source_checkpoint, expected_sha256=source_sha, editable=support, limits=PatchLimits(**limits))
    gen = torch.Generator().manual_seed(seed)
    for name in edit.edited():
        base = edit.load_original(name)
        delta = (edit.load(name).double() - base.double()).flatten()
        count = int((delta != 0).sum())
        norm = float(delta.norm())
        positions = torch.randperm(delta.numel(), generator=gen)[:count]
        direction = torch.randn(count, generator=gen, dtype=torch.float64)
        values = direction / direction.norm() * norm
        cap = limits['max_abs_delta']
        for _ in range(50):  # respect |delta| <= cap while keeping the norm: redistribute clipped mass
            over = values.abs() > cap
            if not over.any():
                break
            values[over] = values[over].sign() * cap
            free = ~over
            rest = math.sqrt(max(norm ** 2 - float(values[over].square().sum()), 0.0))
            values[free] = values[free] / values[free].norm() * rest
        new = torch.zeros_like(delta)
        new[positions] = values
        control.save_edit(name, (base.double() + new.view_as(base)).to(base.dtype))
    return control.export(Path(out))


def run(contract_path, out):
    import h5py
    import torch
    from lewam.models.lewam import build_model
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from weight_space_repair.checkpoints import sha256_file
    from weight_space_repair.native import configure, digest, prepare_start, rollout
    from weight_space_repair.wsp_io import atomic_json
    from weight_space_repair.wsp_store import PatchLimits, WeightStore
    configure()
    contract = json.loads(Path(contract_path).read_text())
    if contract.get('status') != 'frozen_before_panel_outcomes':
        raise PermissionError('frozen evaluation contract required')
    for path, h in contract['hashes'].items():
        if sha256_file(path) != h:
            raise ValueError(f'hash differs: {path}')
    out = Path(out)
    resumed = out.exists()
    out.mkdir(parents=True, exist_ok=True)
    log = out / 'sessions.json'
    sessions = json.loads(log.read_text()) if log.exists() else []
    sessions.append(dict(pid=os.getpid(), started=time.time(), resumed=resumed))
    atomic_json(log, sessions)
    panel = json.loads(Path(contract['panel']).read_text())['records']
    cfg = json.loads(Path(contract['config']).read_text())
    with h5py.File(contract['dataset']) as h:
        metadata = json.loads(h['data'].attrs['env_args'])
    starts = out / 'starts'
    if not (starts / 'lock.json').exists():
        cases = []
        for r in panel:
            case = prepare_start(metadata, r['environment_seed'], r['flow_seed'], r['horizon'], starts / f'{r["index"]:03d}')
            cases.append(dict(case=case, index=r['index']))
        atomic_json(starts / 'lock.json', dict(cases=cases, all_locked_before_policy_inference=True))
    cases = json.loads((starts / 'lock.json').read_text())['cases']
    cases = selected_cases(cases, contract)
    rows_path = out / 'rows.jsonl'
    done = set()
    if rows_path.exists():
        done = {(r['endpoint'], r['index']) for r in map(json.loads, rows_path.read_text().splitlines())}
    for endpoint in contract['endpoints']:
        label = endpoint['label']
        todo = [c for c in cases if (label, c['index']) not in done
                and not (out / 'episodes' / label / f'{c["index"]:03d}').exists()]
        if not todo:
            continue
        store = WeightStore(endpoint['checkpoint'], expected_sha256=endpoint['checkpoint_sha256'],
                            editable=contract['support'],
                            limits=PatchLimits(**endpoint.get('limits', contract['limits'])))
        if endpoint.get('patch'):
            store.import_patch(Path(endpoint['patch']))
        model = build_model(cfg).cuda().eval().requires_grad_(False)
        model.load_state_dict({k: store.load(k) for k in store.names}, strict=True)
        for c in todo:
            i = c['index']
            runtime = SquareRuntime(metadata, seed=c['case']['environment_seed'])
            row = dict(endpoint=label, source=endpoint['source'], arm=endpoint['arm'], index=i)
            try:
                result = rollout(model, cfg, runtime, (starts / f'{i:03d}' / 'model.xml').read_text(),
                                 np.load(starts / f'{i:03d}' / 'state.npy'), c['case'],
                                 out / 'episodes' / label / f'{i:03d}', maximum_seconds=contract['episode_seconds'])
                row.update(success=result['success'], steps=result['steps'], trace_sha256=result['trace_sha256'])
            except Exception as exc:  # recorded, never rerun
                row.update(success=None, error=f'{type(exc).__name__}: {exc}')
            finally:
                runtime.close()
            with rows_path.open('a') as f:
                f.write(json.dumps(row) + '\n')
            print(json.dumps(row), flush=True)
        del model
        torch.cuda.empty_cache()
    atomic_json(out / completion_name(contract), dict(
        status='complete', contract=contract['name'], endpoints=[e['label'] for e in contract['endpoints']],
        indices=contract.get('indices'), rows_in_file=len(rows_path.read_text().splitlines())))


if __name__ == '__main__':
    command = sys.argv[1]
    if command == 'freeze':
        freeze(sys.argv[2])
    elif command == 'control':
        setup = json.loads((HERE / 'rendered_prompts/SETUP.json').read_text())
        spec = setup['sessions'][f'{sys.argv[2]}_E']
        print(json.dumps(random_control(spec['checkpoint'], spec['checkpoint_sha256'], sys.argv[3], sys.argv[4],
                                        int(sys.argv[5]), setup['support'], setup['limits'])['stats']))
    elif command == 'run':
        run(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
