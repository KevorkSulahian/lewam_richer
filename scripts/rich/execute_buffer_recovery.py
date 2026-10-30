"""Single-use, supervised 104-case recovery; heartbeat and fail-closed sequencing."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import file_sha256
from lewam.rich_supervision.buffer_recovery import validate_inventory
from scripts.rich.research_program import write_new
OUT = ROOT.parent / 'artifacts/research_v2/projector_buffer_recovery_v1'
ORIGINAL = ROOT.parent / 'artifacts/research_v2/projector_buffer_execution_v1'
CONTRACT = ROOT / 'experiments/rich_supervision/research_v2/PROJECTOR_BUFFER_RECOVERY_CONTRACT.json'
PYTHON = ROOT.parent / 'artifacts/research_v2/native_runtime/bin/python'


def status(value):
    value = dict(value, controller_pid=os.getpid(), heartbeat_unix=time.time(), invocation_id=os.environ.get('INVOCATION_ID'))
    temporary = OUT / 'status.tmp'; temporary.write_text(json.dumps(value, indent=2)+'\n')
    os.replace(temporary, OUT / 'status.json')


def verify(c):
    for path, sha in c['source_hashes'].items():
        if file_sha256(ROOT / path) != sha: raise ValueError('Frozen source changed: ' + path)
    validate_inventory(c, ORIGINAL)


def main():
    OUT.mkdir(exist_ok=False)
    c = json.loads(CONTRACT.read_text()); identity = file_sha256(CONTRACT)
    write_new(OUT / 'authorization.json', dict(contract_sha256=identity, scope=c['authorization'],
        maximum_new_attempts=104, retry_case=['original_rich', 40], paid_spend_cap_usd=0,
        controller_pid=os.getpid(), invocation_id=os.environ.get('INVOCATION_ID')))
    child = None; completed = []
    def stop(*_): raise KeyboardInterrupt('Supervised recovery stopped')
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    try:
        verify(c)
        for arm in c['arm_order']:
            verify(c)
            command = [str(PYTHON), str(ROOT / 'scripts/rich/evaluate_buffer_recovery.py'), '--contract', str(CONTRACT),
                '--arm', arm, '--output', str(OUT / 'evaluate' / arm), '--execute-local']
            started = time.time()
            with (OUT / f'{arm}.log').open('x') as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                write_new(OUT / f'{arm}_started.json', dict(command=command, pid=child.pid, started=started))
                while child.poll() is None:
                    status(dict(status='running', arm=arm, child_pid=child.pid, started=started, completed=completed))
                    if time.time()-started > c['evaluation_seconds_per_arm']+c['startup_shutdown_grace_seconds']:
                        raise TimeoutError('Recovery arm exceeded scope')
                    try: child.wait(timeout=5)
                    except subprocess.TimeoutExpired: pass
            if child.returncode: raise RuntimeError(f'{arm} exited {child.returncode}; stop dependents, no retries')
            path = OUT / 'evaluate' / arm / 'summary.json'; summary = json.loads(path.read_text())
            assert summary['contract_sha256'] == identity and summary['case_indices'] == c['new_case_indices'][arm]
            assert summary['checkpoint_sha256'] == c['checkpoint_hashes'][arm]
            parent = json.loads((ROOT / c['parent_contract_path']).read_text())
            assert [r['case'] for r in summary['outcomes']] == [parent['evaluation']['cases'][i] for i in c['new_case_indices'][arm]]
            receipt = dict(arm=arm, cases=len(summary['outcomes']), seconds=time.time()-started, summary_sha256=file_sha256(path))
            write_new(OUT / f'{arm}_completed.json', receipt); completed.append(receipt); child = None
        verify(c)
        done = dict(status='complete', completed=completed, contract_sha256=identity, new_attempts=104, paid_jobs=0, optimizer_updates=0)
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
