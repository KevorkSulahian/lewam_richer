"""One explicitly authorized resume with separate execution and original training identities."""
from corrective_weight_common import *
from corrective_weight_common import validate_inputs as validate_original
PRIOR=OUT
OUT=ROOT.parent/'artifacts/research_v2/corrective_weight_recovery_execution_v1'
SUP=ROOT.parent/'artifacts/research_v2/corrective_weight_recovery_supervisor_v1'
RECOVERY=BASE/'CORRECTIVE_WEIGHT_RECOVERY_CONTRACT.json'

def validate_inputs():
    c=validate_original();r=json.loads(RECOVERY.read_text())
    assert sha(CONTRACT)==r['original_contract_sha256']
    for p,h in r['source_hashes'].items():assert sha(ROOT/p)==h,p
    for p,h in r['input_hashes'].items():assert sha(ROOT.parent/p)==h,p
    assert not (PRIOR/'evaluate').exists() and not (PRIOR/'completion.json').exists()
    c['authorization']=r['authorization'];return c

def validate_partial(s):
    import torch,math
    from lewam.rich_supervision.history_pilot import epoch_schedule
    expected=dict(identity=sha(CONTRACT),arm='original_rich',ordinary_count=10640,corrective_count=7791,passes=10,batch_size=4,seed=7,checkpoint_every=100,corrective_weight=.1)
    assert s['spec']==expected and s['cursor']==6800 and len(s['metrics'])==6800
    counts=dict(ordinary=0,corrective=0)
    for e in range(3):
        for i,(a,b) in enumerate(epoch_schedule(10640,7791,4,7,e)):
            step=e*2660+i
            if step>=6800:break
            row=s['metrics'][step];assert row['update']==step+1 and row['ordinary_examples']==len(a) and row['corrective_examples']==len(b)
            assert all(math.isfinite(row[k]) for k in ('ordinary','preclip_norm'))
            assert row['corrective'] is None or math.isfinite(row['corrective'])
            counts['ordinary']+=len(a);counts['corrective']+=len(b)
    assert counts==s['counts']==dict(ordinary=27200,corrective=19918)
    assert all(torch.isfinite(v).all() for v in s['model'].values())
    assert s['optimizer']['state']
    for state in s['optimizer']['state'].values():
        for v in state.values():
            if torch.is_tensor(v):assert torch.isfinite(v).all()
    source=torch.load(ROOT.parent/'artifacts/research_v2/information_cache_inputs_v1/lewam_best.pt',map_location='cpu',weights_only=True)
    for k,v in source.items():
        if k.startswith('encoder.'):assert torch.equal(v,s['model']['native.'+k])
    return counts
