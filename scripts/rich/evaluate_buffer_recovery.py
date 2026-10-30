"""Only the manifest's missing cases; unchanged native evaluator, no fitting."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import file_sha256
from lewam.rich_supervision.buffer_recovery import validate_inventory, run_selected
from scripts.rich.research_program import write_new


def main():
    p = argparse.ArgumentParser(); p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--arm', required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute-local', action='store_true'); args = p.parse_args()
    if args.output.exists(): raise FileExistsError('Existing recovery arm; never repeat')
    r = json.loads(args.contract.read_text())
    if not args.execute_local or r['status'] != 'ready_local_recovery' or args.arm not in r['new_case_indices']:
        raise ValueError('Explicit fixed local recovery required')
    for path, sha in r['source_hashes'].items():
        if file_sha256(ROOT / path) != sha: raise ValueError('Source changed: ' + path)
    original = ROOT.parent / 'artifacts/research_v2/projector_buffer_execution_v1'
    validate_inventory(r, original)
    base_path = ROOT / r['parent_contract_path']
    if file_sha256(base_path) != r['parent_contract_sha256']: raise ValueError('Parent contract changed')
    c = json.loads(base_path.read_text())
    import shutil
    if shutil.disk_usage(ROOT.parent).free < r['minimum_free_bytes']: raise ValueError('Insufficient free space')
    import h5py
    import torch
    from lewam.rich_supervision.history_pilot_runner import build_arm
    from lewam.rich_supervision.history_pilot_eval import evaluate_case
    from lewam.rich_supervision.square_runtime import SquareRuntime
    torch.set_num_threads(4); torch.set_num_interop_threads(4); torch.manual_seed(c['seed'])
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    assets = ROOT.parent / 'artifacts/research_v2/information_cache_inputs_v1'
    for name, sha in c['assets'].items():
        if file_sha256(assets / name) != sha: raise ValueError('Source asset changed')
    cfg = json.loads((assets / 'lewam_config.json').read_text())
    model, _ = build_arm(cfg, torch.load(assets / 'lewam_best.pt', map_location='cpu', weights_only=True), args.arm)
    checkpoint_path = original / 'derived' / args.arm / 'checkpoint.pt'
    if file_sha256(checkpoint_path) != r['checkpoint_hashes'][args.arm]: raise ValueError('Derived checkpoint changed')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if checkpoint['spec']['identity'] != r['parent_contract_sha256'] or checkpoint['spec']['arm'] != args.arm or checkpoint['cursor'] != c['updates_per_arm']:
        raise ValueError('Wrong derived endpoint')
    model.load_state_dict(checkpoint['model'], strict=True); model.eval()
    assert all(not m.training for m in model.modules())
    dataset = ROOT.parent / 'artifacts/square/source/demo_v15.hdf5'
    if file_sha256(dataset) != c['dataset_sha256']: raise ValueError('Dataset changed')
    tick = time.monotonic()
    with h5py.File(dataset, 'r') as h5:
        runtime = SquareRuntime(json.loads(h5['data'].attrs['env_args']))
        try:
            def evaluate(index, case, output):
                if time.monotonic() - tick >= r['evaluation_seconds_per_arm']:
                    raise TimeoutError('Recovery evaluation scope exhausted; no retry')
                return evaluate_case(model, cfg, runtime, h5['data'][case['episode_id']], case, output,
                    history=args.arm.startswith('history_'), write_receipt=write_new)
            rows = run_selected(r['new_case_indices'][args.arm], c['evaluation']['cases'], args.output, evaluate, write_new)
            write_new(args.output / 'summary.json', dict(arm=args.arm, outcomes=rows,
                case_indices=r['new_case_indices'][args.arm], checkpoint_sha256=file_sha256(checkpoint_path),
                contract_sha256=file_sha256(args.contract), parent_contract_sha256=r['parent_contract_sha256']))
        finally:
            runtime.close()


if __name__ == '__main__':
    main()
