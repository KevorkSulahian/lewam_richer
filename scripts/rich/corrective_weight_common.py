"""Bounded corrective-weight experiment identity and endpoint checks."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import file_sha256 as sha
BASE=ROOT/'experiments/rich_supervision/research_v2'
OLD=ROOT.parent/'artifacts/research_v2/source_encoder_lock_execution_v1'
OUT=ROOT.parent/'artifacts/research_v2/corrective_weight_execution_v1'
SUP=ROOT.parent/'artifacts/research_v2/corrective_weight_supervisor_v1'
CONTRACT=BASE/'CORRECTIVE_WEIGHT_CONTRACT.json'
PYTHON=ROOT.parent/'artifacts/research_v2/native_runtime/bin/python'

def validate_inputs():
    c=json.loads(CONTRACT.read_text());old=json.loads((BASE/'SOURCE_ENCODER_LOCK_CONTRACT.json').read_text())
    assert c['experiment']=='corrective_weight_v1' and c['corrective_weight']==.1
    for p,h in {**old['source_hashes'],**c['source_hashes']}.items():assert sha(ROOT/p)==h,p
    for p,h in c['control_hashes'].items():assert sha(ROOT.parent/p)==h,p
    assert c['evaluation']['cases']==old['evaluation']['cases']
    for k in ('assets','cache','dataset_sha256','seed','passes','batch_size_per_source','updates_per_arm','optimizer','native_weights','preprocessing'):assert c[k]==old[k],k
    assert sha(ROOT.parent/c['cache']['path']/'manifest.json')==c['cache']['manifest_sha256']
    for name,h in c['assets'].items():assert sha(ROOT.parent/'artifacts/research_v2/information_cache_inputs_v1'/name)==h
    assert sha(ROOT.parent/c['preflight']['path'])==c['preflight']['sha256']
    assert json.loads((ROOT.parent/c['preflight']['path']).read_text())['passed']
    return c

def validate_endpoint(path):
    import torch
    s=torch.load(path,map_location='cpu',weights_only=False)
    assert s['spec']['identity']==sha(CONTRACT) and s['spec']['arm']=='original_rich' and s['spec']['corrective_weight']==.1
    assert s['cursor']==26600 and len(s['metrics'])==26600 and s['counts']==dict(ordinary=106400,corrective=77910)
    assert all(torch.isfinite(v).all() for v in s['model'].values())
    from lewam.rich_supervision.history_pilot import epoch_schedule
    for e in range(10):
        for i,(a,b) in enumerate(epoch_schedule(10640,7791,4,7,e)):
            row=s['metrics'][e*2660+i]
            assert row['update']==e*2660+i+1 and row['ordinary_examples']==len(a) and row['corrective_examples']==len(b)
    source=torch.load(ROOT.parent/'artifacts/research_v2/information_cache_inputs_v1/lewam_best.pt',map_location='cpu',weights_only=True)
    for k,v in source.items():
        if k.startswith('encoder.'):assert torch.equal(v,s['model']['native.'+k])
    return dict(checkpoint_sha256=sha(path),counts=s['counts'],corrective_weight=.1)
