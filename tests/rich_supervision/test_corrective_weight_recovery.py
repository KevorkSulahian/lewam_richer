import pytest
torch=pytest.importorskip('torch')
from lewam.rich_supervision.corrective_weight_runner import run_arm

def test_weighted_resume_matches_uninterrupted(tmp_path):
    def build():
        torch.manual_seed(7);m=torch.nn.Linear(2,2);return m,torch.optim.AdamW(m.parameters(),lr=.01)
    def batch(source,ids):return torch.ones(len(ids),2)*(1 if source=='ordinary' else 3)
    def loss(m,x):return (m(x)-torch.randn_like(x)).square().mean()
    def run(m,o,p,**kw):return run_arm(m,o,batch,loss,arm='original_rich',identity='synthetic',output=p,ordinary_count=8,corrective_count=5,passes=2,batch_size=2,seed=7,checkpoint_every=1,corrective_weight=.1,**kw)
    a,ao=build();run(a,ao,tmp_path/'full.pt')
    b,bo=build();run(b,bo,tmp_path/'split.pt',max_updates=3)
    b,bo=build();run(b,bo,tmp_path/'split.pt',resume=True)
    def equal(a,b):
        if torch.is_tensor(a):assert torch.equal(a,b)
        elif isinstance(a,dict):
            assert a.keys()==b.keys()
            for k in a:equal(a[k],b[k])
        elif isinstance(a,(list,tuple)):
            assert len(a)==len(b)
            for x,y in zip(a,b):equal(x,y)
        else:assert a==b
    equal(torch.load(tmp_path/'full.pt',weights_only=False),torch.load(tmp_path/'split.pt',weights_only=False))
    with pytest.raises(ValueError,match='Completed fit'):run(b,bo,tmp_path/'split.pt',resume=True)

def test_failed_resume_blocks_evaluation(tmp_path,monkeypatch):
    import importlib.util,json
    from pathlib import Path
    scripts=Path(__file__).resolve().parents[2]/'scripts/rich';monkeypatch.syspath_prepend(str(scripts))
    spec=importlib.util.spec_from_file_location('weight_recovery_test',scripts/'execute_corrective_weight_recovery.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    monkeypatch.setattr(m,'OUT',tmp_path/'out');monkeypatch.setattr(m,'validate_inputs',lambda:{'authorization':'synthetic'})
    monkeypatch.setattr(m,'sha',lambda p:'h');monkeypatch.setattr(m.signal,'signal',lambda *args:None)
    calls=[]
    class Failed:
        pid=123;returncode=1
        def __init__(self,cmd,**kw):calls.append(cmd)
        def poll(self):return 1
    monkeypatch.setattr(m.subprocess,'Popen',Failed)
    with pytest.raises(RuntimeError,match='fit original_rich exited'):m.main()
    assert len(calls)==1 and 'resume_corrective_weight.py' in calls[0][1]
    assert json.loads((m.OUT/'failure.json').read_text())['completed']==[]
    with pytest.raises(FileExistsError):m.main()
