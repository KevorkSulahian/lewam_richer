"""Recovery must preserve trajectory state and stop dependents on failure."""
import importlib.util,json,sys
from pathlib import Path
import pytest
torch=pytest.importorskip('torch')
from torch import nn
from lewam.rich_supervision.spatial_residual import SpatialResidualEncoder
from lewam.rich_supervision.history_pilot_runner import run_arm

class Source(nn.Module):
    def __init__(self):
        super().__init__();self.trunk=nn.Conv2d(3,4,1);self.norm=nn.BatchNorm1d(4)
    def forward(self,x):return self.norm(self.trunk(x).mean((2,3)))

def test_spatial_resume_exact_model_optimizer_coverage(tmp_path):
    def build():
        torch.manual_seed(7);m=SpatialResidualEncoder(Source(),4,'spatial',channels=4,hidden=3)
        return m,torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.01)
    def batch(source,ids):return torch.arange(len(ids)*3*4*4,dtype=torch.float32).reshape(len(ids),3,4,4)/100
    def loss(m,x):return (m(x)-torch.randn(len(x),4)).square().mean()
    def run(m,o,p,**kw):return run_arm(m,o,batch,loss,arm='original_rich',identity='synthetic',output=p,ordinary_count=8,corrective_count=5,passes=2,batch_size=2,seed=7,checkpoint_every=1,**kw)
    a,ao=build();before={k:v.clone() for k,v in a.source.state_dict().items()};run(a,ao,tmp_path/'full.pt')
    b,bo=build();run(b,bo,tmp_path/'split.pt',max_updates=3)
    b,bo=build();run(b,bo,tmp_path/'split.pt',resume=True)
    left=torch.load(tmp_path/'full.pt',weights_only=False);right=torch.load(tmp_path/'split.pt',weights_only=False)
    def equal(a,b):
        if torch.is_tensor(a):assert torch.equal(a,b)
        elif isinstance(a,dict):
            assert a.keys()==b.keys()
            for k in a:equal(a[k],b[k])
        elif isinstance(a,(list,tuple)):
            assert len(a)==len(b)
            for x,y in zip(a,b):equal(x,y)
        else:assert a==b
    equal(left,right)
    assert all(torch.equal(v,before[k]) for k,v in b.source.state_dict().items())
    with pytest.raises(ValueError,match='Completed fit'):run(b,bo,tmp_path/'split.pt',resume=True)

def test_failed_resume_blocks_evaluations(tmp_path,monkeypatch):
    scripts=Path(__file__).resolve().parents[2]/'scripts/rich';monkeypatch.syspath_prepend(str(scripts))
    spec=importlib.util.spec_from_file_location('recovery_control',scripts/'execute_spatial_recovery.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    monkeypatch.setattr(m,'OUT',tmp_path/'out');monkeypatch.setattr(m,'validate_inputs',lambda:({'authorization':'synthetic'},{}));monkeypatch.setattr(m,'sha',lambda p:'h');monkeypatch.setattr(m.signal,'signal',lambda *a:None)
    calls=[]
    class Failed:
        pid=123;returncode=1
        def __init__(self,cmd,**kw):calls.append(cmd)
        def poll(self):return 1
    monkeypatch.setattr(m.subprocess,'Popen',Failed)
    with pytest.raises(RuntimeError,match='fit spatial_rich exited'):m.main()
    assert len(calls)==1 and 'resume_spatial_recovery.py' in calls[0][-1]
    assert json.loads((m.OUT/'failure.json').read_text())['completed']==[]
    with pytest.raises(FileExistsError):m.main()
