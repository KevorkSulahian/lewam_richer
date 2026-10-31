"""Native no-update engineering check, real fit histories with synthetic candidates."""
import os,sys,json,math
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from lewam.rich_supervision.source_encoder_lock import build_arm,assert_encoder_equal
from lewam.rich_supervision.history_pilot_cache import CachedPilotData
from lewam.rich_supervision.paired_flow_objective import native_paired_loss
from scripts.rich.research_program import write_new

def main():
    out=ROOT.parent/'artifacts/research_v2/paired_flow_native_preflight_v3';out.mkdir(exist_ok=False)
    torch.set_num_threads(2);torch.set_num_interop_threads(2);torch.manual_seed(7)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assets=ROOT.parent/'artifacts/research_v2/information_cache_inputs_v1';cfg=json.loads((assets/'lewam_config.json').read_text())
    state=torch.load(assets/'lewam_best.pt',map_location='cpu',weights_only=True)
    model,_=build_arm(cfg,state,'original_rich');reference,_=build_arm(cfg,state,'original_rich');reference.requires_grad_(False)
    data=CachedPilotData(ROOT.parent/'artifacts/research_v2/history_pilot_fit_cache_v1',cfg)
    try:
        batch=data('ordinary',[0,1,2,3]);teacher=batch['actions'][:,0].clone();student=teacher+.1
        eligible=torch.tensor([True,True,False,False],device='cuda')
        before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        loss=native_paired_loss(model,reference,batch,teacher,student,eligible,seed=123)
        print('equal source loss:',repr(float(loss.detach())),flush=True)
        assert abs(float(loss.detach())-math.log(2))<64*torch.finfo(loss.dtype).eps
        loss.backward()
        assert model.training and not model.native.encoder.training
        assert all(p.grad is None for p in reference.parameters())
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters() if p.requires_grad)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        assert_encoder_equal(model,state)
        assert all(torch.equal(v.detach().cpu(),before[k]) for k,v in model.state_dict().items())
        model.zero_grad(set_to_none=True)
        equal=native_paired_loss(model,reference,batch,teacher,teacher,eligible,seed=123);equal.backward()
        assert all(p.grad is None or p.grad.abs().max()<1e-7 for p in model.parameters())
        write_new(out/'passed.json',dict(passed=True,initial_equal_source_loss=float(loss.detach()),equal_source_absolute_tolerance=64*torch.finfo(loss.dtype).eps,
             identical_candidate_gradient_zero=True,reference_no_gradient=True,downstream_gradient=True,
             state_unchanged=True,optimizer_updates=0,simulator_actions=0,
             evidence='Native real fit histories, synthetic candidate differences; not learning or preference quality evidence'))
        print((out/'passed.json').read_text())
    finally:data.close()
if __name__=='__main__':main()
