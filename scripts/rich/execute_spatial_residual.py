"""Single-use staged spatial screen; ordinary retention gates all rich work."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rich.research_program import write_new
from lewam.rich_supervision.provenance import file_sha256
OUT=ROOT.parent/'artifacts/research_v2/spatial_residual_execution_v1'
CONTRACT=ROOT/'experiments/rich_supervision/research_v2/SPATIAL_RESIDUAL_CONTRACT.json'
PYTHON=ROOT.parent/'artifacts/research_v2/native_runtime/bin/python'


def status(value):
    value=dict(value,controller_pid=os.getpid(),heartbeat_unix=time.time(),invocation_id=os.environ.get('INVOCATION_ID'))
    p=OUT/'status.tmp';p.write_text(json.dumps(value,indent=2)+'\n');os.replace(p,OUT/'status.json')


def main():
    OUT.mkdir(exist_ok=False);c=json.loads(CONTRACT.read_text());identity=file_sha256(CONTRACT)
    write_new(OUT/'authorization.json',dict(scope=c['authorization'],contract_sha256=identity,invocation_id=os.environ.get('INVOCATION_ID'),paid_jobs=0,retries=0))
    child=None;completed=[]
    def stop(*_):raise KeyboardInterrupt('Owned spatial screen stopped')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        preflight=ROOT.parent/c['preflight']['path']
        assert file_sha256(preflight)==c['preflight']['sha256'] and json.loads(preflight.read_text())['passed']
        for supervision in ('ordinary','rich'):
            arms=[mode+'_'+supervision for mode in ('pooled','spatial')]
            for stage in ('fit','evaluate'):
                for arm in arms:
                    for p,h in c['source_hashes'].items():assert file_sha256(ROOT/p)==h,p
                    output=OUT/stage/arm
                    command=[str(PYTHON),str(ROOT/'scripts/rich'/('run_spatial_residual.py' if stage=='fit' else 'evaluate_spatial_residual.py')),'--contract',str(CONTRACT),'--arm',arm,'--output',str(output),'--execute-local']
                    if stage=='evaluate':command+=['--checkpoint',str(OUT/'fit'/arm/'latest.pt')]
                    started=time.time();limit=c['limits']['seconds_per_invocation'] if stage=='fit' else c['limits']['evaluation_seconds_per_arm']
                    with (OUT/f'{stage}_{arm}.log').open('x') as log:
                        child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        write_new(OUT/f'{stage}_{arm}_started.json',dict(pid=child.pid,command=command,started=started))
                        while child.poll() is None:
                            status(dict(status='running',stage=stage,arm=arm,started=started,child_pid=child.pid,completed=completed))
                            if time.time()-started>limit+600:raise TimeoutError('Call scope exhausted; no retry')
                            try:child.wait(timeout=5)
                            except subprocess.TimeoutExpired:pass
                    if child.returncode:raise RuntimeError(f'{stage} {arm} exited {child.returncode}')
                    if stage=='fit':
                        import torch
                        receipt=json.loads((output/f"receipt_{c['updates_per_arm']}.json").read_text());assert receipt['status']=='complete_fixed_endpoint'
                        checkpoint=torch.load(output/'latest.pt',map_location='cpu',weights_only=False)
                        assert checkpoint['spec']['identity']==identity and checkpoint['cursor']==c['updates_per_arm']
                        assert checkpoint['logical_arm']==arm and checkpoint['spatial_mode']==arm.split('_')[0]
                        expected=dict(ordinary=106400,corrective=77910 if supervision=='rich' else 0)
                        assert checkpoint['counts']==expected and len(checkpoint['metrics'])==checkpoint['cursor']
                        assert all(torch.isfinite(v).all() for v in checkpoint['model'].values())
                        verification=dict(counts=expected,checkpoint_sha256=file_sha256(output/'latest.pt'));del checkpoint
                    else:
                        result=json.loads((output/'summary.json').read_text())
                        assert result['contract_sha256']==identity and [r['case'] for r in result['outcomes']]==c['evaluation']['cases']
                        verification=dict(cases=len(result['outcomes']),successes=sum(r['success'] for r in result['outcomes']),summary_sha256=file_sha256(output/'summary.json'))
                    item=dict(stage=stage,arm=arm,seconds=time.time()-started,verification=verification)
                    write_new(OUT/f'{stage}_{arm}_completed.json',item);completed.append(item);child=None
            if supervision=='ordinary':
                scores={r['arm']:r['verification']['successes'] for r in completed if r['stage']=='evaluate'}
                passed=all(v>=41 for v in scores.values())
                write_new(OUT/'ordinary_gate.json',dict(passed=passed,scores=scores,threshold=41))
                if not passed:
                    done=dict(status='closed_at_ordinary_gate',contract_sha256=identity,completed=completed,rich_work_executed=False,paid_jobs=0)
                    write_new(OUT/'completion.json',done);status(done);return
        done=dict(status='complete',contract_sha256=identity,completed=completed,paid_jobs=0)
        write_new(OUT/'completion.json',done);status(done)
    except BaseException as exc:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        failure=dict(status='stopped_incomplete',error=f'{type(exc).__name__}: {exc}',completed=completed,paid_jobs=0)
        write_new(OUT/'failure.json',failure);status(failure);raise
if __name__=='__main__':main()
