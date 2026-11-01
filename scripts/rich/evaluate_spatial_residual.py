"""Explicit local development scoring; never schedules paid jobs or fitting."""
import argparse,json,os,sys,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import file_sha256
from scripts.rich.research_program import write_new


def main():
    p=argparse.ArgumentParser();p.add_argument('--contract',type=Path,required=True)
    p.add_argument('--arm',required=True);p.add_argument('--checkpoint',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--execute-local',action='store_true')
    args=p.parse_args();c=json.loads(args.contract.read_text())
    if c.get('experiment')!='spatial_residual_v1':raise ValueError('Wrong experiment contract')
    if not args.execute_local or c['status']!='ready_local_pilot':raise ValueError('Explicit ready local scope required')
    if args.arm not in c['arms']:raise ValueError('Unknown evaluation arm')
    import shutil
    if shutil.disk_usage(ROOT.parent).free<c['limits']['minimum_free_bytes']:
        raise ValueError('Insufficient free storage for the declared local evaluation')
    for path,sha in c['source_hashes'].items():
        if file_sha256(ROOT/path)!=sha:raise ValueError('Contract source changed')
    import h5py,torch
    from lewam.rich_supervision.spatial_residual import build_arm
    from lewam.rich_supervision.history_pilot_eval import evaluate_case
    from lewam.rich_supervision.square_runtime import SquareRuntime
    torch.set_num_threads(4);torch.set_num_interop_threads(4);torch.manual_seed(c['seed'])
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assets=ROOT.parent/'artifacts/research_v2/information_cache_inputs_v1'
    for name,sha in c['assets'].items():
        if file_sha256(assets/name)!=sha:raise ValueError('Source asset mismatch')
    cfg=json.loads((assets/'lewam_config.json').read_text())
    mode,supervision=args.arm.split('_')
    source_state=torch.load(assets/'lewam_best.pt',map_location='cpu',weights_only=True)
    model,_=build_arm(cfg,source_state,mode=mode)
    if args.arm!='frozen':
        if args.checkpoint is None:raise ValueError('Final checkpoint required')
        checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        if (checkpoint['cursor']!=c['updates_per_arm'] or checkpoint['spec']['arm']!='original_'+supervision or checkpoint.get('logical_arm')!=args.arm or checkpoint.get('spatial_mode')!=mode
                or checkpoint['spec']['identity']!=file_sha256(args.contract)):
            raise ValueError('Only the declared final endpoint may be scored')
        model.load_state_dict(checkpoint['model'],strict=True)
    elif args.checkpoint is not None:raise ValueError('Frozen reference accepts no replacement checkpoint')
    for key,value in model.native.encoder.source.state_dict().items():
        if not torch.equal(value.cpu(),source_state['encoder.'+key]):raise ValueError('Source encoder changed')
    model.eval();args.output.mkdir(parents=True,exist_ok=False)
    dataset=ROOT.parent/'artifacts/square/source/demo_v15.hdf5'
    if file_sha256(dataset)!=c['dataset_sha256']:raise ValueError('Dataset mismatch')
    tick=time.monotonic()
    with h5py.File(dataset,'r') as h5:
        runtime=SquareRuntime(json.loads(h5['data'].attrs['env_args']))
        try:
            outcomes=[]
            for index,case in enumerate(c['evaluation']['cases']):
                if time.monotonic()-tick>=c['limits']['evaluation_seconds_per_arm']:
                    raise TimeoutError('Evaluation time scope exhausted; preserve partial work, no auto-retry')
                outcomes.append(evaluate_case(model,cfg,runtime,h5['data'][case['episode_id']],case,
                    args.output/f'case_{index:03d}',history=args.arm.startswith('history_'),write_receipt=write_new))
            write_new(args.output/'summary.json',dict(arm=args.arm,outcomes=outcomes,
                checkpoint_sha256=file_sha256(args.checkpoint or assets/'lewam_best.pt'),contract_sha256=file_sha256(args.contract)))
        finally:runtime.close()


if __name__=='__main__':main()
