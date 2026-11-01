"""Native ordinary-data engineering checks, disposable weights and no rollouts."""
import os,sys,json,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from lewam.rich_supervision.spatial_residual import build_arm
from lewam.rich_supervision.source_encoder_lock import build_arm as baseline
from lewam.rich_supervision.history_pilot_cache import CachedPilotData
from lewam.models.module import SIGReg
from scripts.rich.research_program import write_new


def main():
    out=ROOT.parent/'artifacts/research_v2/spatial_residual_preflight_v1';out.mkdir(exist_ok=False)
    torch.set_num_threads(4);torch.set_num_interop_threads(4);torch.manual_seed(7)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assets=ROOT.parent/'artifacts/research_v2/information_cache_inputs_v1'
    cfg=json.loads((assets/'lewam_config.json').read_text());state=torch.load(assets/'lewam_best.pt',map_location='cpu',weights_only=True)
    data=CachedPilotData(ROOT.parent/'artifacts/research_v2/history_pilot_fit_cache_v1',cfg)
    reference,_=baseline(cfg,state,'original_ordinary');reference.eval();reg=SIGReg().cuda();results={}
    try:
        batch=data('ordinary',[0,1,2,3])
        for mode in ('pooled','spatial'):
            torch.manual_seed(7);model,opt=build_arm(cfg,state,mode=mode);model.eval()
            with torch.no_grad():
                torch.manual_seed(19);a=model.loss_terms(batch,sigreg=reg)[0]
                torch.manual_seed(19);b=reference.loss_terms(batch,sigreg=reg)[0]
                torch.testing.assert_close(a,b,rtol=0,atol=0)
                a=model.predict_actions(batch['images'],batch['history_pad'],generator=torch.Generator(device='cuda').manual_seed(42))
                b=reference.predict_actions(batch['images'],batch['history_pad'],generator=torch.Generator(device='cuda').manual_seed(42))
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            ids={id(p) for p in model.native.encoder.source.parameters()}
            assert not ids.intersection(id(p) for g in opt.param_groups for p in g['params'])
            torch.cuda.reset_peak_memory_stats();times=[]
            for step in range(3):
                model.train();assert not model.native.encoder.source.training
                opt.zero_grad(set_to_none=True);torch.manual_seed(7+step)
                torch.cuda.synchronize();start=time.monotonic()
                loss=model.loss_terms(batch,sigreg=reg)[0];assert torch.isfinite(loss);loss.backward()
                assert model.native.encoder.output.weight.grad.abs().sum()>0
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
                torch.cuda.synchronize();times.append(time.monotonic()-start)
                for k,v in model.native.encoder.source.state_dict().items():assert torch.equal(v.cpu(),state['encoder.'+k]),k
            restored,_=build_arm(cfg,state,mode=mode);restored.load_state_dict(model.state_dict(),strict=True);restored.train()
            assert not restored.native.encoder.source.training
            results[mode]=dict(exact_initial_prediction_and_loss_parity=True,source_encoder_unchanged=True,
                optimizer_exclusion=True,reload=True,disposable_ordinary_updates=3,
                adapter_parameters=sum(p.numel() for n,p in model.native.encoder.named_parameters() if not n.startswith('source.')),
                ordinary_update_seconds=times,peak_allocated_bytes=torch.cuda.max_memory_allocated())
            del model,opt,restored
        assert results['pooled']['adapter_parameters']==results['spatial']['adapter_parameters']
        write_new(out/'passed.json',dict(passed=True,modes=results,research_fits=0,simulator_actions=0,paid_jobs=0,
                    limitation='Real fit ordinary batch; three disposable updates per mode, not retained learning or task-success evidence'))
        print((out/'passed.json').read_text())
    except BaseException as exc:
        write_new(out/'failure.json',dict(error=f'{type(exc).__name__}: {exc}'));raise
    finally:data.close()
if __name__=='__main__':main()
