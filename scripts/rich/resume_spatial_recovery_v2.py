"""One explicit resume; original checkpoints remain immutable."""
import os,sys,json,shutil
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from spatial_recovery_common_v2 import *
from scripts.rich.research_program import write_new

def main():
    import torch
    from lewam.models.module import SIGReg
    from lewam.rich_supervision.spatial_residual import build_arm
    from lewam.rich_supervision.history_pilot_cache import CachedPilotData
    from lewam.rich_supervision.history_pilot_runner import run_arm,native_objective,atomic_checkpoint
    r,c=validate_inputs()
    torch.set_num_threads(4);torch.set_num_interop_threads(4);torch.manual_seed(7)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assets=ROOT.parent/'artifacts/research_v2/information_cache_inputs_v1'
    saved=OLD/'fit/spatial_rich/latest.pt'
    s=torch.load(saved,map_location='cpu',weights_only=False);validate_saved(s,sha(ORIGINAL))
    cfg=json.loads((assets/'lewam_config.json').read_text())
    source=torch.load(assets/'lewam_best.pt',map_location='cpu',weights_only=True)
    model,optimizer=build_arm(cfg,source,mode='spatial')
    model.load_state_dict(s['model'],strict=True);optimizer.load_state_dict(s['optimizer'])
    dest=OUT/'fit/spatial_rich';dest.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(saved,dest/'latest.pt');assert sha(saved)==sha(dest/'latest.pt')
    write_new(dest/'resume_intent.json',dict(original_sha256=sha(saved),cursor=5000,recovery_contract_sha256=sha(CONTRACT)))
    data=CachedPilotData(ROOT.parent/c['cache']['path'],cfg)
    try:
        result=run_arm(model,optimizer,data,native_objective(SIGReg().cuda()),arm='original_rich',identity=sha(ORIGINAL),output=dest/'latest.pt',ordinary_count=10640,corrective_count=7791,passes=10,batch_size=4,seed=7,seconds_limit=7200,resume=True,checkpoint_every=100)
        assert result['status']=='complete_fixed_endpoint' and result['cursor']==26600,'Incomplete fit; no evaluation'
        endpoint=torch.load(dest/'latest.pt',map_location='cpu',weights_only=False)
        validate_saved(endpoint,sha(ORIGINAL),cursor=26600)
        endpoint.update(spatial_mode='spatial',logical_arm='spatial_rich',recovery_contract_sha256=sha(CONTRACT))
        atomic_checkpoint(dest/'latest.pt',endpoint)
        write_new(dest/'receipt_26600.json',result)
    finally:data.close()
if __name__=='__main__':main()
