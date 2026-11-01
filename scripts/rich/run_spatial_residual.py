"""Explicit local-only fit entrypoint. No submission, evaluation or automatic expansion."""
import argparse,json,os,sys,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import file_sha256
from scripts.rich.research_program import write_new


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--contract',type=Path,required=True)
    parser.add_argument('--arm',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--execute-local',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    c=json.loads(args.contract.read_text())
    if c.get('experiment')!='spatial_residual_v1':raise ValueError('Wrong experiment contract')
    if args.resume:raise ValueError('No retries or resumes authorized for this experiment')
    if not args.execute_local:raise ValueError('Fit is opt-in: --execute-local required')
    if c['status']!='ready_local_pilot' or args.arm not in c['arms']:
        raise ValueError('Unready contract or unknown arm')
    import shutil
    if shutil.disk_usage(ROOT.parent).free<c['limits']['minimum_free_bytes']:
        raise ValueError('Insufficient free storage for the declared local pilot')
    for path,sha in c['source_hashes'].items():
        if file_sha256(ROOT/path)!=sha:raise ValueError(f'Contract source changed: {path}')
    cache=ROOT.parent/c['cache']['path']
    if file_sha256(cache/'manifest.json')!=c['cache']['manifest_sha256']:
        raise ValueError('Cache identity mismatch')
    import torch
    from lewam.models.module import SIGReg
    from lewam.rich_supervision.history_pilot_cache import CachedPilotData
    from lewam.rich_supervision.history_pilot_runner import native_objective,run_arm
    from lewam.rich_supervision.spatial_residual import build_arm
    torch.set_num_threads(4);torch.set_num_interop_threads(4)
    torch.manual_seed(c['seed']);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assets=ROOT.parent/'artifacts/research_v2/information_cache_inputs_v1'
    for name,sha in c['assets'].items():
        if file_sha256(assets/name)!=sha:raise ValueError('Source checkpoint/config changed')
    cfg=json.loads((assets/'lewam_config.json').read_text())
    data=CachedPilotData(cache,cfg)
    mode,supervision=args.arm.split('_')
    source_state=torch.load(assets/'lewam_best.pt',map_location='cpu',weights_only=True)
    model,optimizer=build_arm(cfg,source_state,mode=mode)
    if args.output.exists() and not args.resume:raise ValueError('Output already exists')
    args.output.mkdir(parents=True,exist_ok=True)
    try:
        result=run_arm(model,optimizer,data,native_objective(SIGReg().cuda()),
            arm='original_'+supervision,identity=file_sha256(args.contract),output=args.output/'latest.pt',
            ordinary_count=len(data.rows['ordinary']),corrective_count=len(data.rows['corrective']),
            passes=c['passes'],batch_size=c['batch_size_per_source'],seed=c['seed'],
            seconds_limit=c['limits']['seconds_per_invocation'],resume=args.resume,
            checkpoint_every=c['checkpoint_every'])
        for key,value in model.native.encoder.source.state_dict().items():
            if not torch.equal(value.cpu(),source_state['encoder.'+key]):raise ValueError('Source encoder changed')
        from lewam.rich_supervision.history_pilot_runner import atomic_checkpoint
        endpoint=torch.load(args.output/'latest.pt',map_location='cpu',weights_only=False)
        endpoint['spatial_mode']=mode;endpoint['logical_arm']=args.arm
        atomic_checkpoint(args.output/'latest.pt',endpoint)
        write_new(args.output/f"receipt_{result['cursor']}.json",result)
    except Exception as exc:
        write_new(args.output/f'failure_{time.time_ns()}.json',dict(error=f'{type(exc).__name__}: {exc}',
            contract_sha256=file_sha256(args.contract),arm=args.arm,
            recovery='Preserve latest.pt and any .partial files; no automatic retry'))
        raise
    finally:data.close()


if __name__=='__main__':main()
