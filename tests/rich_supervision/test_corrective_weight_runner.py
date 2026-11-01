import pytest
torch=pytest.importorskip('torch')
from lewam.rich_supervision import history_pilot_runner as old
from lewam.rich_supervision import corrective_weight_runner as new

def test_unit_weight_exact_old_runner_and_ordinary_unchanged(tmp_path):
    def build():
        torch.manual_seed(7);m=torch.nn.Linear(2,2);return m,torch.optim.AdamW(m.parameters(),lr=.01)
    def batch(source,ids):return torch.ones(len(ids),2)*(1 if source=='ordinary' else 3)
    def loss(m,x):return (m(x)-torch.randn_like(x)).square().mean()
    for arm in ('original_ordinary','original_rich'):
        checkpoints=[]
        for tag,runner,kw in [('old',old,{}),('new',new,dict(corrective_weight=1.0))]+([('low',new,dict(corrective_weight=.1))] if arm.endswith('ordinary') else []):
            m,o=build();p=tmp_path/f'{arm}_{tag}.pt'
            runner.run_arm(m,o,batch,loss,arm=arm,identity='synthetic',output=p,ordinary_count=8,corrective_count=5,passes=2,batch_size=2,seed=7,checkpoint_every=1,**kw)
            checkpoints.append(torch.load(p,weights_only=False))
        for b in checkpoints[1:]:
            a=checkpoints[0];assert a['metrics']==b['metrics'] and a['counts']==b['counts']
            for k,v in a['model'].items():assert torch.equal(v,b['model'][k])
            for k,state in a['optimizer']['state'].items():
                for name,v in state.items():assert torch.equal(v,b['optimizer']['state'][k][name])

def test_weight_applies_only_to_corrective_gradient_before_clip(tmp_path):
    def fit(weight):
        m=torch.nn.Linear(1,1,bias=False);m.weight.data.zero_();o=torch.optim.SGD(m.parameters(),lr=.01)
        def batch(source,ids):return torch.tensor([[1. if source=='ordinary' else 2.]])
        def loss(m,x):return (m(x)-.1).square().sum()
        new.run_arm(m,o,batch,loss,arm='original_rich',identity='synthetic',output=tmp_path/f'{weight}.pt',ordinary_count=1,corrective_count=1,passes=1,batch_size=1,corrective_weight=weight)
        return m.weight.item()
    assert fit(.1)==pytest.approx(.01*(.2+.1*.4))
    assert fit(1.)==pytest.approx(.01*(.2+.4))

def test_failed_fit_blocks_evaluation_and_duplicate_launch(tmp_path,monkeypatch):
    import importlib.util,json
    from pathlib import Path
    scripts=Path(__file__).resolve().parents[2]/'scripts/rich';monkeypatch.syspath_prepend(str(scripts))
    spec=importlib.util.spec_from_file_location('weight_controller_test',scripts/'execute_corrective_weight.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    monkeypatch.setattr(m,'OUT',tmp_path/'out');monkeypatch.setattr(m,'validate_inputs',lambda:{'authorization':'synthetic'})
    monkeypatch.setattr(m,'sha',lambda p:'h');monkeypatch.setattr(m.signal,'signal',lambda *args:None)
    calls=[]
    class Failed:
        pid=123;returncode=1
        def __init__(self,cmd,**kw):calls.append(cmd)
        def poll(self):return 1
    monkeypatch.setattr(m.subprocess,'Popen',Failed)
    with pytest.raises(RuntimeError,match='fit original_rich exited'):m.main()
    assert len(calls)==1 and 'run_corrective_weight.py' in calls[0][1]
    assert json.loads((m.OUT/'failure.json').read_text())['completed']==[]
    with pytest.raises(FileExistsError):m.main()
