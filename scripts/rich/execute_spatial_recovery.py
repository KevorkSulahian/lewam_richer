"""Single-use recovery controller with stale-progress and elapsed-time bounds."""
import json,os,signal,subprocess,time,shutil
from spatial_recovery_common import *
from scripts.rich.research_program import write_new

def status(value):
    value.update(wall=time.time(),monotonic=time.monotonic(),pid=os.getpid(),invocation_id=os.environ.get('INVOCATION_ID'))
    p=OUT/'status.tmp';p.write_text(json.dumps(value,indent=2)+'\n');os.replace(p,OUT/'status.json')

def main():
    OUT.mkdir(exist_ok=False);child=None;completed=[]
    def stop(*_):raise KeyboardInterrupt('Owned recovery stopped')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        r,c=validate_inputs()
        write_new(OUT/'authorization.json',dict(scope=r['authorization'],recovery_contract_sha256=sha(CONTRACT),invocation_id=os.environ.get('INVOCATION_ID'),paid_jobs=0))
        stages=[('fit','spatial_rich'),('evaluate','pooled_rich'),('evaluate','spatial_rich')]
        for stage,arm in stages:
            validate_inputs()
            assert shutil.disk_usage(ROOT.parent).free>=50*1024**3
            if stage=='fit':command=[str(PYTHON),str(ROOT/'scripts/rich/resume_spatial_recovery.py')]
            else:
                cp=(OLD if arm=='pooled_rich' else OUT)/'fit'/arm/'latest.pt'
                command=[str(PYTHON),str(ROOT/'scripts/rich/evaluate_spatial_residual.py'),'--contract',str(ORIGINAL),'--arm',arm,'--checkpoint',str(cp),'--output',str(OUT/'evaluate'/arm),'--execute-local']
            start=time.time();tick=time.monotonic();last=tick;fingerprint=None;last_probe=0;telemetry={}
            with (OUT/f'{stage}_{arm}.log').open('x') as log:
                child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                write_new(OUT/f'{stage}_{arm}_started.json',dict(command=command,pid=child.pid,wall=start,monotonic=tick))
                while child.poll() is None:
                    now=time.monotonic()
                    if stage=='fit':
                        p=OUT/'fit'/arm/'latest.pt';stamp=(p.stat().st_mtime_ns,p.stat().st_size) if p.exists() else None
                    else:stamp=len(list((OUT/'evaluate'/arm).glob('case_*/outcome.json')))
                    if stamp!=fingerprint:fingerprint=stamp;last=now
                    if now-last_probe>=60:
                        probe=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
                        telemetry=dict(gpu=probe.stdout.strip(),gpu_returncode=probe.returncode)
                        if stage=='fit' and p.exists():
                            import torch
                            saved=torch.load(p,map_location='cpu',weights_only=False);telemetry['cursor']=saved['cursor'];del saved
                        last_probe=now
                    status(dict(status='running',stage=stage,arm=arm,child_pid=child.pid,completed=completed,progress=stamp,stale_seconds=now-last,warning='stale progress' if now-last>=300 else None,telemetry=telemetry))
                    limit=7800 if stage=='fit' else 4200
                    if now-tick>limit or time.time()-start>limit:raise TimeoutError('Invocation elapsed bound exceeded; no retry')
                    if now-last>600:raise TimeoutError('No committed progress for ten minutes; no retry')
                    try:child.wait(timeout=5)
                    except subprocess.TimeoutExpired:pass
            if child.returncode:raise RuntimeError(f'{stage} {arm} exited {child.returncode}')
            if stage=='fit':
                import torch
                cp=OUT/'fit'/arm/'latest.pt';s=torch.load(cp,map_location='cpu',weights_only=False)
                validate_saved(s,sha(ORIGINAL),cursor=26600)
                assert s['logical_arm']==arm and s['recovery_contract_sha256']==sha(CONTRACT)
                verification=dict(checkpoint_sha256=sha(cp),counts=s['counts']);del s
            else:
                summary=OUT/'evaluate'/arm/'summary.json';s=json.loads(summary.read_text())
                assert s['contract_sha256']==sha(ORIGINAL) and [v['case'] for v in s['outcomes']]==c['evaluation']['cases']
                verification=dict(cases=48,successes=sum(v['success'] for v in s['outcomes']),summary_sha256=sha(summary))
            item=dict(stage=stage,arm=arm,seconds=time.monotonic()-tick,verification=verification)
            write_new(OUT/f'{stage}_{arm}_completed.json',item);completed.append(item);child=None
        done=dict(status='complete',contract_sha256=sha(ORIGINAL),recovery_contract_sha256=sha(CONTRACT),completed=json.loads((OLD/'failure.json').read_text())['completed']+completed,paid_jobs=0)
        write_new(OUT/'completion.json',done);status(done)
    except BaseException as exc:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        failure=dict(status='stopped_incomplete',error=f'{type(exc).__name__}: {exc}',completed=completed,paid_jobs=0)
        write_new(OUT/'failure.json',failure);status(failure);raise
if __name__=='__main__':main()
