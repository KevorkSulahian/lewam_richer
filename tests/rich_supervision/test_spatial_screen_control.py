"""Synthetic process receipts verify that an ordinary gate blocks rich work."""
import importlib.util,json
from pathlib import Path
import pytest

def test_failed_ordinary_gate_never_launches_rich(tmp_path,monkeypatch):
    torch=pytest.importorskip('torch')
    path=Path(__file__).resolve().parents[2]/'scripts/rich/execute_spatial_residual.py'
    spec=importlib.util.spec_from_file_location('spatial_controller_test',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    contract=tmp_path/'contract.json';preflight=tmp_path/'passed.json';preflight.write_text('{"passed":true}')
    cases=[{'episode_id':str(i)} for i in range(48)]
    c=dict(authorization='synthetic',preflight=dict(path=str(preflight),sha256='h'),source_hashes={},limits=dict(seconds_per_invocation=10,evaluation_seconds_per_arm=10),updates_per_arm=1,evaluation=dict(cases=cases))
    contract.write_text(json.dumps(c));monkeypatch.setattr(m,'OUT',tmp_path/'run');monkeypatch.setattr(m,'CONTRACT',contract)
    monkeypatch.setattr(m,'file_sha256',lambda _: 'h');monkeypatch.setattr(m.signal,'signal',lambda *args:None)
    calls=[]
    class Process:
        pid=123;returncode=0
        def __init__(self,command,**kwargs):
            arm=command[command.index('--arm')+1];out=Path(command[command.index('--output')+1]);out.mkdir(parents=True)
            stage='fit' if 'run_spatial_residual.py' in command[1] else 'evaluate';calls.append((stage,arm))
            if stage=='fit':(out/'receipt_1.json').write_text('{"status":"complete_fixed_endpoint"}')
            else:
                successes=40 if arm=='pooled_ordinary' else 43
                (out/'summary.json').write_text(json.dumps(dict(contract_sha256='h',outcomes=[dict(case=v,success=i<successes) for i,v in enumerate(cases)])))
        def poll(self):return self.returncode
    monkeypatch.setattr(m.subprocess,'Popen',Process)
    def checkpoint(path,**kwargs):
        arm=Path(path).parent.name
        return dict(spec=dict(identity='h'),cursor=1,logical_arm=arm,spatial_mode=arm.split('_')[0],counts=dict(ordinary=106400,corrective=0),metrics=[{}],model=dict(dummy=torch.zeros(1)))
    monkeypatch.setattr(torch,'load',checkpoint)
    m.main()
    assert calls==[('fit','pooled_ordinary'),('fit','spatial_ordinary'),('evaluate','pooled_ordinary'),('evaluate','spatial_ordinary')]
    done=json.loads((m.OUT/'completion.json').read_text())
    assert done['status']=='closed_at_ordinary_gate' and not done['rich_work_executed']
