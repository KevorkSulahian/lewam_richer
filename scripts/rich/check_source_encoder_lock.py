"""Disposable native optimizer checks; never produces a research endpoint."""
import os,sys,json,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from lewam.rich_supervision.source_encoder_lock import build_arm,assert_encoder_equal
from lewam.rich_supervision.history_pilot_runner import build_arm as baseline
from lewam.rich_supervision.history_pilot_cache import CachedPilotData
from lewam.models.module import SIGReg
from scripts.rich.research_program import write_new

def main():
    out=ROOT.parent/'artifacts/research_v2/source_encoder_lock_preflight_v1'
    out.mkdir(exist_ok=False)
    torch.set_num_threads(4);torch.set_num_interop_threads(4)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assets=ROOT.parent/'artifacts/research_v2/information_cache_inputs_v1'
    cfg=json.loads((assets/'lewam_config.json').read_text())
    state=torch.load(assets/'lewam_best.pt',map_location='cpu',weights_only=True)
    data=CachedPilotData(ROOT.parent/'artifacts/research_v2/history_pilot_fit_cache_v1',cfg)
    try:
        batches=[data(s,[0,1,2,3]) for s in ('ordinary','corrective')]
        torch.manual_seed(7);model,opt=build_arm(cfg,state,'original_rich')
        reference,_=baseline(cfg,state,'original_rich');reference.eval();model.eval()
        reg=SIGReg().cuda()
        with torch.no_grad():
            torch.manual_seed(71);a=model.loss_terms(batches[0],sigreg=reg)[0]
            torch.manual_seed(71);b=reference.loss_terms(batches[0],sigreg=reg)[0]
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        del reference
        encoder_ids={id(p) for p in model.native.encoder.parameters()}
        assert not encoder_ids.intersection(id(p) for g in opt.param_groups for p in g['params'])
        timings=[];torch.cuda.reset_peak_memory_stats()
        for repeat in range(3):
            model.train();assert not model.native.encoder.training
            opt.zero_grad(set_to_none=True);torch.cuda.synchronize();tick=time.monotonic()
            for offset,batch in enumerate(batches):
                torch.manual_seed(7+repeat*2+offset)
                loss=model.loss_terms(batch,sigreg=reg)[0];assert torch.isfinite(loss);loss.backward()
            assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters() if p.requires_grad)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step();assert_encoder_equal(model,state)
            torch.cuda.synchronize();timings.append(time.monotonic()-tick)
        restored,_=build_arm(cfg,state,'original_rich');restored.load_state_dict(model.state_dict(),strict=True)
        restored.train();assert not restored.native.encoder.training;assert_encoder_equal(restored,state)
        write_new(out/'passed.json',dict(passed=True,disposable_optimizer_updates=3,
            full_encoder_unchanged=True,optimizer_exclusion=True,parent_train_and_reload=True,
            initial_native_objective_exact_parity=True,downstream_gradients=True,
            rich_update_seconds=timings,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            no_research_endpoint_saved=True,simulator_actions=0,paid_jobs=0))
        print((out/'passed.json').read_text())
    finally:data.close()
if __name__=='__main__':main()
