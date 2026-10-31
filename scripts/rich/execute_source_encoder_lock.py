"""Single-use local controller for the explicitly authorized two encoder-locked fits/two evaluations."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rich.research_program import write_new
from lewam.rich_supervision.provenance import file_sha256
OUT=ROOT.parent/'artifacts/research_v2/source_encoder_lock_execution_v1'
CONTRACT=ROOT/'experiments/rich_supervision/research_v2/SOURCE_ENCODER_LOCK_CONTRACT.json'
PYTHON=ROOT.parent/'artifacts/research_v2/native_runtime/bin/python'


def status(value):
    value=dict(value,controller_pid=os.getpid(),heartbeat_unix=time.time(),invocation_id=os.environ.get('INVOCATION_ID'))
    temporary=OUT/'status.tmp'
    temporary.write_text(json.dumps(value,indent=2)+'\n');os.replace(temporary,OUT/'status.json')


def main():
    OUT.mkdir(exist_ok=False)
    c=json.loads(CONTRACT.read_text());identity=file_sha256(CONTRACT)
    write_new(OUT/'authorization.json',dict(scope='User said do it after source encoder lock specification; two local fits and two evaluations, zero paid spend',
        contract_sha256=identity,controller_sha256=file_sha256(__file__),invocation_id=os.environ.get('INVOCATION_ID'),fits=c['arms'],
        evaluation_arms=c['arms'],paid_jobs=0,retries=0,
        seconds_per_call=c['limits']['seconds_per_invocation'],startup_shutdown_grace_seconds=600))
    env=dict(os.environ,MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4')
    preflight=ROOT.parent/c['preflight']['path']
    if file_sha256(preflight)!=c['preflight']['sha256'] or not json.loads(preflight.read_text())['passed']:raise ValueError('Native preflight missing or changed')
    child=None
    def stop(*_):
        if child is not None and child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
        raise KeyboardInterrupt('Local pilot explicitly interrupted')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    completed=[]
    try:
        for stage,arms in [('fit',c['arms']),('evaluate',c['arms'])]:
            for arm in arms:
                for path,sha in c['source_hashes'].items():
                    if file_sha256(ROOT/path)!=sha:raise ValueError('Frozen source drift: '+path)
                output=OUT/stage/arm
                command=[str(PYTHON),str(ROOT/'scripts/rich'/('run_source_encoder_lock.py' if stage=='fit' else 'evaluate_source_encoder_lock.py')),
                    '--contract',str(CONTRACT),'--arm',arm,'--output',str(output),'--execute-local']
                if stage=='evaluate' and arm!='frozen':command+=['--checkpoint',str(OUT/'fit'/arm/'latest.pt')]
                started=time.time()
                with (OUT/f'{stage}_{arm}.log').open('x') as log:
                    child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    write_new(OUT/f'{stage}_{arm}_started.json',dict(pid=child.pid,command=command,started=started))
                    status(dict(status='running',stage=stage,arm=arm,pid=child.pid,started=started,completed=completed))
                    limit=(c['limits']['seconds_per_invocation'] if stage=='fit' else c['limits']['evaluation_seconds_per_arm'])+600
                    while child.poll() is None:
                        status(dict(status='running',stage=stage,arm=arm,pid=child.pid,started=started,completed=completed))
                        if time.time()-started > limit:raise TimeoutError(f'{stage} {arm} exceeded local scope')
                        try:child.wait(timeout=5)
                        except subprocess.TimeoutExpired:pass
                    code=child.returncode
                if code:raise RuntimeError(f'{stage} {arm} exited {code}; preserve log, no retry')
                if stage=='fit':
                    import torch
                    receipt=json.loads((output/f"receipt_{c['updates_per_arm']}.json").read_text())
                    assert receipt['status']=='complete_fixed_endpoint'
                    checkpoint=torch.load(output/'latest.pt',map_location='cpu',weights_only=False)
                    expected=dict(ordinary=c['examples_per_arm']['ordinary'],corrective=c['examples_per_arm']['corrective_rich_only'] if arm.endswith('_rich') else 0)
                    assert checkpoint['spec']['identity']==identity and checkpoint['counts']==expected
                    assert checkpoint['cursor']==c['updates_per_arm'] and len(checkpoint['metrics'])==checkpoint['cursor']
                    assert all(torch.isfinite(v).all() for v in checkpoint['model'].values())
                    verification=dict(counts=expected,updates=checkpoint['cursor'],checkpoint_sha256=file_sha256(output/'latest.pt'))
                    del checkpoint
                else:
                    result=json.loads((output/'summary.json').read_text())
                    assert result['contract_sha256']==identity and len(result['outcomes'])==len(c['evaluation']['cases'])
                    assert [r['case'] for r in result['outcomes']]==c['evaluation']['cases']
                    verification=dict(cases=len(result['outcomes']),successes=sum(r['success'] for r in result['outcomes']),summary_sha256=file_sha256(output/'summary.json'))
                item=dict(stage=stage,arm=arm,seconds=time.time()-started,verification=verification)
                write_new(OUT/f'{stage}_{arm}_completed.json',item);completed.append(item)
                child=None
        status(dict(status='complete',completed=completed,paid_jobs=0))
        write_new(OUT/'completion.json',dict(status='complete',contract_sha256=identity,completed=completed,paid_jobs=0))
    except BaseException as exc:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        failure=dict(status='stopped_incomplete',error=f'{type(exc).__name__}: {exc}',completed=completed,paid_jobs=0)
        write_new(OUT/'failure.json',failure);status(failure);raise


if __name__=='__main__':main()
