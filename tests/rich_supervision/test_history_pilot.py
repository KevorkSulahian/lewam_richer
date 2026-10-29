from collections import Counter
import pytest
from lewam.rich_supervision.history_pilot import epoch_schedule, population


def test_full_real_population_schedule_and_replay():
    for epoch in (0,1,9):
        schedule = epoch_schedule(10640,7791,4,7,epoch)
        assert len(schedule)==2660
        assert Counter(i for a,b in schedule for i in a)==Counter(range(10640))
        assert Counter(i for a,b in schedule for i in b)==Counter(range(7791))
        assert schedule==epoch_schedule(10640,7791,4,7,epoch)
    assert epoch_schedule(8,5,4,7,0)!=epoch_schedule(8,5,4,7,1)
    with pytest.raises(ValueError): epoch_schedule(2,8,4,7,0)


def test_population_uses_takeover_without_dropping_first_command():
    rows=population([dict(source='corrective',episode_id='d',case_id='c',first_start=80,starts=3)],'corrective')
    assert rows==[('c',80),('c',81),('c',82)]


def test_optimizer_checkpoint_resume_matches_uninterrupted(tmp_path):
    torch=pytest.importorskip('torch')
    from lewam.rich_supervision.history_pilot_runner import run_arm
    def make():
        torch.manual_seed(3)
        model=torch.nn.Sequential(torch.nn.Linear(2,4),torch.nn.Dropout(.2),torch.nn.Linear(4,1))
        return model,torch.optim.AdamW(model.parameters(),lr=.01)
    def get_batch(source,indices):
        x=torch.tensor([[i,i+1] for i in indices],dtype=torch.float32)
        return x, x.sum(1,keepdim=True)+(source=='corrective')
    loss=lambda model,batch:(model(batch[0])-batch[1]).square().mean()
    options=dict(arm='history_rich',identity='synthetic-only',ordinary_count=8,
        corrective_count=5,passes=3,batch_size=2,seed=7,checkpoint_every=3)
    full,opt=make()
    result=run_arm(full,opt,get_batch,loss,output=tmp_path/'full.pt',**options)
    part,partopt=make()
    stopped=run_arm(part,partopt,get_batch,loss,output=tmp_path/'part.pt',max_updates=5,**options)
    assert stopped['cursor']==5
    restored,restoredopt=make()
    resumed=run_arm(restored,restoredopt,get_batch,loss,output=tmp_path/'part.pt',resume=True,**options)
    assert result==resumed
    for name,value in full.state_dict().items():
        torch.testing.assert_close(value,restored.state_dict()[name],rtol=0,atol=0)
    a=opt.state_dict(); b=restoredopt.state_dict()
    assert a['param_groups']==b['param_groups']
    for key,values in a['state'].items():
        for name,value in values.items(): torch.testing.assert_close(value,b['state'][key][name],rtol=0,atol=0)
    with pytest.raises(ValueError,match='Completed'):
        run_arm(restored,restoredopt,get_batch,loss,output=tmp_path/'part.pt',resume=True,**options)
    with pytest.raises(ValueError,match='mismatch'):
        run_arm(restored,restoredopt,get_batch,loss,output=tmp_path/'part.pt',resume=True,**dict(options,seed=8))


def test_four_arm_builder_preserves_source_and_optimizer():
    torch=pytest.importorskip('torch')
    pytest.importorskip('stable_pretraining')
    import json
    from pathlib import Path
    from lewam.rich_supervision.research_program import resolve_config
    from lewam.rich_supervision.research_models import ResearchLeWAM
    from lewam.rich_supervision.history_pilot_runner import build_arm
    from lewam.rich_supervision.history_pilot import ARMS
    cfg=json.loads((Path(__file__).parents[2]/'experiments/rich_supervision/research_v2/base_model.json').read_text())
    cfg.update(img_size=32,encoder_backbone='resnet18',z_dim=16,proj_hidden=32,d_model=16,depth=1)
    torch.set_num_threads(2)
    source=ResearchLeWAM(resolve_config(cfg,{'id':'test'})).native.state_dict()
    for arm in ARMS:
        model,optimizer=build_arm(cfg,source,arm,device='cpu')
        for key,value in source.items(): torch.testing.assert_close(value,model.native.state_dict()[key],rtol=0,atol=0)
        assert optimizer.param_groups[0]['lr']==1e-5
        assert optimizer.param_groups[0]['weight_decay']==1e-4
        assert hasattr(model,'action_projection')==arm.startswith('history_')


def test_single_use_evaluation_preserves_trace_and_rejects_replay(tmp_path,monkeypatch):
    torch=pytest.importorskip('torch')
    pytest.importorskip('stable_worldmodel')
    import hashlib
    import numpy as np
    from lewam.rich_supervision import history_pilot_eval as evaluator
    from scripts.rich.research_program import write_new
    class Demo(dict):
        attrs={'model_file':'synthetic xml'}
    demo=Demo(states=np.zeros((1,45),np.float64))
    class Runtime:
        steps=0
        def reset(self,*a,**k):return np.zeros((224,224,3),np.uint8)
        def state(self):return np.zeros(45)
        def step(self,a):
            self.steps+=1
            return np.zeros((224,224,3),np.uint8),self.steps==2
    class Policy:
        view_keys=['pixels']
        def __init__(self,*a,**k):pass
        def set_env(self,env):pass
        def get_action(self,info):return np.zeros((1,7),np.float32)
        def step_and_acknowledge(self,fn,commands):return fn(commands)
    monkeypatch.setattr(evaluator,'ActionHistoryPolicy',Policy)
    model=torch.nn.Linear(1,1)
    case=dict(state_sha256=hashlib.sha256(demo['states'][0].tobytes()).hexdigest(),
        xml_sha256=hashlib.sha256(b'synthetic xml').hexdigest(),horizon=4,flow_seed=3,environment_seed=4)
    runtime=Runtime()
    result=evaluator.evaluate_case(model,{},runtime,demo,case,tmp_path/'case',history=True,write_receipt=write_new)
    assert result['success'] and result['steps']==2
    assert (tmp_path/'case/video.mp4').stat().st_size>0
    with np.load(tmp_path/'case/trace.npz') as z:assert z['actions'].shape==(2,7)
    with pytest.raises(FileExistsError):
        evaluator.evaluate_case(model,{},runtime,demo,case,tmp_path/'case',history=True,write_receipt=write_new)
    assert runtime.steps==2


def test_cached_provider_rejects_corruption_and_matches_native_boundary(tmp_path):
    torch=pytest.importorskip('torch')
    import json,numpy as np
    from lewam.rich_supervision.history_pilot_cache import CachedPilotData
    from lewam.rich_supervision.provenance import file_sha256
    cfg=dict(action_mean=[0.]*7,action_std=[1.]*7,history_len=2,history_stride=1,
        num_actions_pred=2,num_states_pred=1,fs=1)
    inventory=[dict(source=s,episode_id=s,starts=2) for s in ('ordinary','corrective')]
    shards={}
    for row in inventory:
        d=tmp_path/row['episode_id'];d.mkdir()
        np.save(d/'actions.npy',np.arange(21,dtype=np.float32).reshape(3,7))
        np.save(d/'images.npy',np.zeros((3,3,32,32),np.uint8))
        shards[row['episode_id']]=dict(files={p.name:file_sha256(p) for p in d.iterdir()})
    (tmp_path/'manifest.json').write_text(json.dumps(dict(status='complete_fit_cache',config=cfg,inventory=inventory,shards=shards)))
    data=CachedPilotData(tmp_path,cfg,device='cpu')
    batch=data('ordinary',[0,1])
    assert batch['executed_history'][1].tolist()==[[False,False],[False,True]]
    torch.testing.assert_close(batch['executed_history'][0][1,-1],torch.arange(7,dtype=torch.float32))
    with (tmp_path/'corrective/actions.npy').open('ab') as f:f.write(b'corruption')
    with pytest.raises(ValueError,match='hash mismatch'):data('corrective',[0])


def test_failed_checkpoint_preserves_prior_state_and_partial_bytes(tmp_path,monkeypatch):
    torch=pytest.importorskip('torch')
    from lewam.rich_supervision.history_pilot_runner import atomic_checkpoint
    path=tmp_path/'latest.pt';atomic_checkpoint(path,{'cursor':1})
    before=path.read_bytes();save=torch.save
    def fail(value,handle):
        handle.write(b'partial evidence');raise OSError('synthetic write failure')
    monkeypatch.setattr(torch,'save',fail)
    with pytest.raises(OSError):atomic_checkpoint(path,{'cursor':2})
    assert path.read_bytes()==before
    partial=list(tmp_path.glob('*.partial'));assert len(partial)==1
    monkeypatch.setattr(torch,'save',save)
    atomic_checkpoint(path,{'cursor':2})
    assert partial[0].read_bytes()==b'partial evidence'
    assert torch.load(path,weights_only=True)['cursor']==2
