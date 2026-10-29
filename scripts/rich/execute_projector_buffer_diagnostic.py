"""Single-use local evaluation of four buffer-restored final checkpoints; no fitting."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import file_sha256
from scripts.rich.research_program import write_new

BASE = ROOT / 'experiments/rich_supervision/research_v2'
CONTRACT = BASE / 'PROJECTOR_BUFFER_CONTRACT.json'
PARENT = ROOT.parent / 'artifacts/research_v2/history_pilot_execution_v1'
OUT = ROOT.parent / 'artifacts/research_v2/projector_buffer_execution_v1'
PYTHON = ROOT.parent / 'artifacts/research_v2/native_runtime/bin/python'
KEYS = ('native.encoder.projector.net.1.running_mean', 'native.encoder.projector.net.1.running_var')


def verify_sources(c):
    if file_sha256(BASE / 'HISTORY_PILOT_CONTRACT.json') != c['intervention']['parent_contract_sha256']:
        raise ValueError('Parent contract changed')
    for path, sha in c['source_hashes'].items():
        if file_sha256(ROOT / path) != sha: raise ValueError('Source changed: ' + path)
    for arm, sha in c['intervention']['original_summary_hashes'].items():
        if file_sha256(PARENT / 'evaluate' / arm / 'summary.json') != sha:
            raise ValueError('Original outcome changed: ' + arm)
    if shutil.disk_usage(ROOT.parent).free < c['limits']['minimum_free_bytes']:
        raise ValueError('Insufficient free storage')


def validate_change(parent, derived, source):
    """Reject any changed tensor except the two declared source-restored buffers."""
    import torch
    if parent.keys() != derived.keys(): raise ValueError('State keys changed')
    changed = []
    for key, before in parent.items():
        after = derived[key]
        if before.shape != after.shape or before.dtype != after.dtype or not torch.isfinite(after).all():
            raise ValueError('Invalid derived tensor: ' + key)
        if not torch.equal(before, after): changed.append(key)
        target = source[key.removeprefix('native.')] if key in KEYS else before
        if not torch.equal(after, target): raise ValueError('Unpermitted tensor change: ' + key)
    if set(changed) != set(KEYS): raise ValueError('Expected exactly two changed buffers')
    return sorted(changed)


def prepare(c, identity):
    import torch
    from lewam.rich_supervision.history_pilot_runner import build_arm
    torch.set_num_threads(2)
    assets = ROOT.parent / 'artifacts/research_v2/information_cache_inputs_v1'
    for name, sha in c['assets'].items():
        if file_sha256(assets / name) != sha: raise ValueError('Source asset changed')
    source = torch.load(assets / 'lewam_best.pt', map_location='cpu', weights_only=True)
    cfg = json.loads((assets / 'lewam_config.json').read_text())
    receipts = {}
    for arm in c['arms']:
        parent_path = PARENT / 'fit' / arm / 'latest.pt'
        if file_sha256(parent_path) != c['intervention']['parent_checkpoint_hashes'][arm]:
            raise ValueError('Parent checkpoint changed')
        saved = torch.load(parent_path, map_location='cpu', weights_only=False)
        if saved['spec']['identity'] != c['intervention']['parent_contract_sha256'] or saved['spec']['arm'] != arm or saved['cursor'] != c['updates_per_arm']:
            raise ValueError('Wrong parent endpoint')
        state = dict(saved['model'])
        for key in KEYS: state[key] = source[key.removeprefix('native.')].clone()
        changed = validate_change(saved['model'], state, source)
        # Evaluator requires the active contract identity. This is provenance metadata,
        # not a claim that the derived artifact was trained under this new contract.
        spec = dict(saved['spec'], identity=identity)
        derived = dict(model=state, cursor=saved['cursor'], spec=spec,
            intervention=dict(parent_checkpoint_sha256=file_sha256(parent_path), changed_keys=changed,
                source_checkpoint_sha256=c['assets']['lewam_best.pt'], optimizer_updates=0))
        model, optimizer = build_arm(cfg, source, arm, device='cpu')
        model.load_state_dict(state, strict=True); model.eval()
        assert all(not m.training for m in model.modules())
        assert set(dict(model.named_parameters())).isdisjoint(KEYS)
        assert set(KEYS).issubset(dict(model.named_buffers()))
        target = OUT / 'derived' / arm / 'checkpoint.pt'; target.parent.mkdir(parents=True)
        temporary = target.with_suffix('.partial')
        torch.save(derived, temporary); os.replace(temporary, target)
        readback = torch.load(target, map_location='cpu', weights_only=False)
        validate_change(saved['model'], readback['model'], source)
        receipts[arm] = dict(derived_sha256=file_sha256(target), **derived['intervention'],
            native_eval_mode_verified=True, strict_native_load_passed=True)
        write_new(target.parent / 'receipt.json', receipts[arm])
        del saved, state, derived, readback, model, optimizer
    return receipts


def status(value):
    temporary = OUT / 'status.tmp'
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, OUT / 'status.json')


def main():
    OUT.mkdir(exist_ok=False)
    c = json.loads(CONTRACT.read_text()); identity = file_sha256(CONTRACT)
    write_new(OUT / 'authorization.json', dict(scope='User said do after four-arm local projector-buffer diagnostic proposal',
        contract_sha256=identity, controller_sha256=file_sha256(__file__), evaluation_arms=c['arms'],
        maximum_cases=192, paid_jobs=0, optimizer_updates=0, retries=0))
    completed = []; child = None
    def stop(*_):
        raise KeyboardInterrupt('Local diagnostic interrupted')
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    try:
        verify_sources(c)
        status(dict(status='preparing', completed=completed))
        receipts = prepare(c, identity)
        write_new(OUT / 'preflight.json', dict(status='passed', arms=receipts, contract_sha256=identity))
        env = dict(os.environ, MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4')
        for arm in c['arms']:
            verify_sources(c)
            checkpoint = OUT / 'derived' / arm / 'checkpoint.pt'
            if file_sha256(checkpoint) != receipts[arm]['derived_sha256']: raise ValueError('Derived artifact changed')
            command = [str(PYTHON), str(ROOT / 'scripts/rich/evaluate_history_pilot.py'), '--contract', str(CONTRACT),
                '--arm', arm, '--checkpoint', str(checkpoint), '--output', str(OUT / 'evaluate' / arm), '--execute-local']
            started = time.time()
            with (OUT / f'{arm}.log').open('x') as log:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                write_new(OUT / f'{arm}_started.json', dict(pid=child.pid, command=command, started=started))
                status(dict(status='running', arm=arm, pid=child.pid, started=started, completed=completed))
                code = child.wait(timeout=c['limits']['evaluation_seconds_per_arm'] + 600)
            if code: raise RuntimeError(f'{arm} exited {code}; no retry')
            path = OUT / 'evaluate' / arm / 'summary.json'
            result = json.loads(path.read_text())
            assert result['checkpoint_sha256'] == receipts[arm]['derived_sha256'] and result['contract_sha256'] == identity
            assert [r['case'] for r in result['outcomes']] == c['evaluation']['cases']
            item = dict(arm=arm, seconds=time.time()-started, cases=len(result['outcomes']),
                successes=sum(r['success'] for r in result['outcomes']), summary_sha256=file_sha256(path))
            write_new(OUT / f'{arm}_completed.json', item); completed.append(item); child = None
        verify_sources(c)
        done = dict(status='complete', completed=completed, contract_sha256=identity, paid_jobs=0, optimizer_updates=0)
        write_new(OUT / 'completion.json', done); status(done)
    except BaseException as exc:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try: child.wait(timeout=30)
            except subprocess.TimeoutExpired: os.killpg(child.pid, signal.SIGKILL); child.wait()
        failure = dict(status='stopped_incomplete', error=f'{type(exc).__name__}: {exc}', completed=completed, paid_jobs=0)
        write_new(OUT / 'failure.json', failure); status(failure); raise


if __name__ == '__main__':
    main()
