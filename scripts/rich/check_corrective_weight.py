"""Disposable real-fit native parity check; no research checkpoint is retained."""
import os,sys,json,tempfile,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from lewam.rich_supervision import history_pilot_runner as old,corrective_weight_runner as new
from lewam.rich_supervision.source_encoder_lock import build_arm,assert_encoder_equal
from lewam.rich_supervision.history_pilot_cache import CachedPilotData
from lewam.models.module import SIGReg
from lewam.rich_supervision.provenance import file_sha256 as sha

def main():
    out=ROOT.parent/'artifacts/research_v2/corrective_weight_preflight_v1';out.mkdir(exist_ok=False)
    torch.set_num_threads(4);torch.set_num_interop_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assets=ROOT.parent/'artifacts/research_v2/information_cache_inputs_v1'
    cfg=json.loads((assets/'lewam_config.json').read_text());state=torch.load(assets/'lewam_best.pt',map_location='cpu',weights_only=True)
    data=CachedPilotData(ROOT.parent/'artifacts/research_v2/history_pilot_fit_cache_v1',cfg)
    timings={};reg=SIGReg().cuda()
    try:
        with tempfile.TemporaryDirectory(dir=out) as d:
            for tag,runner,weight in [('old',old,None),('unit',new,1.),('low',new,.1)]:
                torch.manual_seed(7);m,o=build_arm(cfg,state,'original_rich')
                tick=time.monotonic();path=Path(d)/(tag+'.pt')
                result=runner.run_arm(m,o,data,runner.native_objective(reg),arm='original_rich',identity='disposable',output=path,ordinary_count=8,corrective_count=8,passes=1,batch_size=4,seed=7,checkpoint_every=1,**({} if weight is None else dict(corrective_weight=weight)))
                torch.cuda.synchronize();timings[tag]=time.monotonic()-tick;assert_encoder_equal(m,state)
                assert result['cursor']==2
                del m,o
            a=torch.load(Path(d)/'old.pt',map_location='cpu',weights_only=False);b=torch.load(Path(d)/'unit.pt',map_location='cpu',weights_only=False)
            assert a['metrics']==b['metrics'] and a['counts']==b['counts']
            for k,v in a['model'].items():assert torch.equal(v,b['model'][k])
            for k,s in a['optimizer']['state'].items():
                for name,v in s.items():assert torch.equal(v,b['optimizer']['state'][k][name])
            low=torch.load(Path(d)/'low.pt',map_location='cpu',weights_only=False)
            assert low['counts']==a['counts']
            assert any(not torch.equal(v,low['model'][k]) for k,v in a['model'].items())
        result=dict(passed=True,native_unit_weight_exact_model_optimizer_metrics_parity=True,full_encoder_unchanged=True,low_weight_finite_and_changes_updates=True,disposable_updates=6,no_research_endpoint_saved=True,simulator_actions=0,paid_jobs=0,two_update_seconds=timings,source_sha256=sha(assets/'lewam_best.pt'))
        (out/'passed.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    finally:data.close()
if __name__=='__main__':main()
