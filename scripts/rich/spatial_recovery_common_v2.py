"""Identity and saved-state checks for the one authorized spatial continuation."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import file_sha256 as sha
BASE=ROOT/'experiments/rich_supervision/research_v2'
OLD=ROOT.parent/'artifacts/research_v2/spatial_residual_execution_v1'
OUT=ROOT.parent/'artifacts/research_v2/spatial_recovery_execution_v2'
SUP=ROOT.parent/'artifacts/research_v2/spatial_recovery_supervisor_v2'
CONTRACT=BASE/'SPATIAL_RECOVERY_V2_CONTRACT.json'
ORIGINAL=BASE/'SPATIAL_RESIDUAL_CONTRACT.json'
PYTHON=ROOT.parent/'artifacts/research_v2/native_runtime/bin/python'

def validate_inputs():
    r=json.loads(CONTRACT.read_text());c=json.loads(ORIGINAL.read_text())
    assert sha(ORIGINAL)==r['original_contract_sha256']
    for path,h in {**c['source_hashes'],**r['source_hashes']}.items():assert sha(ROOT/path)==h,path
    for path,h in r['input_hashes'].items():assert sha(ROOT.parent/path)==h,path
    assert sha(ROOT.parent/c['cache']['path']/'manifest.json')==c['cache']['manifest_sha256']
    for name,h in c['assets'].items():assert sha(ROOT.parent/'artifacts/research_v2/information_cache_inputs_v1'/name)==h
    assert not (OLD/'completion.json').exists()
    assert json.loads((OLD/'ordinary_gate.json').read_text())['passed']
    for arm in ('pooled_rich','spatial_rich'):assert not (OLD/'evaluate'/arm).exists()
    return r,c

def validate_saved(s,identity,*,cursor=5000):
    import torch
    from lewam.rich_supervision.history_pilot import epoch_schedule
    expected_spec=dict(identity=identity,arm='original_rich',ordinary_count=10640,corrective_count=7791,passes=10,batch_size=4,seed=7,checkpoint_every=100)
    if s['cursor']!=cursor or s['spec']!=expected_spec:raise ValueError('Wrong saved cursor or original specification')
    if len(s['metrics'])!=cursor:raise ValueError('Invalid metric ledger')
    counts=dict(ordinary=0,corrective=0)
    for e in range(10):
        for i,(ordinary,corrective) in enumerate(epoch_schedule(10640,7791,4,7,e)):
            step=e*2660+i
            if step>=cursor:break
            row=s['metrics'][step]
            assert row['update']==step+1 and row['ordinary_examples']==len(ordinary) and row['corrective_examples']==len(corrective)
            counts['ordinary']+=len(ordinary);counts['corrective']+=len(corrective)
    assert counts==s['counts']
    assert s['optimizer']['state']
    assert all(torch.isfinite(v).all() for v in s['model'].values())
    for state in s['optimizer']['state'].values():
        for v in state.values():
            if torch.is_tensor(v):assert torch.isfinite(v).all()
    source=torch.load(ROOT.parent/'artifacts/research_v2/information_cache_inputs_v1/lewam_best.pt',map_location='cpu',weights_only=True)
    for k,v in source.items():
        if k.startswith('encoder.'):assert torch.equal(v,s['model']['native.encoder.source.'+k[8:]])
    return counts
