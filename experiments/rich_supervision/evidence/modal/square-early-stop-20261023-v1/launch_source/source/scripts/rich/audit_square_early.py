"""Reproduce the retained pass30 native validation objective before scoring."""
from pathlib import Path
import argparse,json,os,sys
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square import ARMS,policy_name,output_root as original_root
from lewam.rich_supervision.square_early import RUN_ID,PASS,output_root
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now

def main():
    import torch
    from lewam.rich_supervision.square_training import Experiment
    from lewam.rich_supervision.reproducibility import state_hash
    p=argparse.ArgumentParser();p.add_argument('--storage',type=Path,required=True);a=p.parse_args()
    old=original_root(a.storage);assert json.loads((old/'controller_summary.json').read_text())['status']=='passed'
    checked=json.loads((old/'weights_verification.json').read_text());assert checked['status']=='passed'
    e=Experiment(a.storage);arms={}
    for arm in ARMS:
        folder=a.storage/'checkpoints'/policy_name(arm);weights=folder/f'pass_{PASS}.pt'
        config=json.loads((folder/'lewam_config.json').read_text());assert config==e.model_cfg
        summary=json.loads((old/'fits'/arm/'summary.json').read_text());assert summary['status']=='passed' and summary['passes']==120
        assert file_sha256(folder/'lewam_best.pt')==checked['arms'][arm]['checkpoint_sha256']
        state=torch.load(weights,map_location='cuda',weights_only=True);e.model.load_state_dict(state,strict=True)
        assert all(torch.isfinite(v).all() for v in state.values())
        validation,count=e.validate();assert count==4390
        original=json.loads((old/'fits'/arm/'history.json').read_text())[PASS-1]['validation']
        for term in ('act','state','reg','zstd'):
            assert np.isclose(validation[term],original[term],atol=1e-5,rtol=1e-5),(arm,term,validation[term],original[term])
        arms[arm]=dict(checkpoint_sha256=file_sha256(weights),model_state_sha256=state_hash(state),
            config_sha256=file_sha256(folder/'lewam_config.json'),checkpoint=str(weights),pass_number=PASS,updates=PASS*269,
            validation_rows=count,recomputed_native_losses={k:validation[k] for k in ('act','state','reg','zstd')},
            original_native_losses={k:original[k] for k in ('act','state','reg','zstd')})
    e.hook.remove()
    result=dict(status='passed',created_at=utc_now(),run_id=RUN_ID,arms=arms,split_sha256=e.split['sha256'],
        contract_sha256=file_sha256(ROOT/'experiments/rich_supervision/SQUARE_EARLY_RUN.md'),
        source_sha256=file_sha256(Path(__file__)),new_training_updates=0,test_evaluated=False,
        early_geometry_head_not_retained=True)
    atomic_json(output_root(a.storage)/'checkpoint_verification.json',result)
    print(json.dumps(dict(status='passed',losses={k:v['recomputed_native_losses'] for k,v in arms.items()})),flush=True)

if __name__=='__main__':main()
