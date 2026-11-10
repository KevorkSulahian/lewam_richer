"""Materialize a qualified FIT-target affine-row fit with actual-dtype edit caps."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from weight_space_repair.checkpoints import load_state_dict, sha256_file
from weight_space_repair.target_compiler import compile_row
from weight_space_repair.wsp_io import atomic_json


def materialize(manifest_path, output):
    manifest_path=Path(manifest_path);m=json.loads(manifest_path.read_text());output=Path(output)
    if m.get('status')!='authorized_frozen' or m.get('partition')!='FIT':
        raise ValueError('frozen FIT-only compilation contract required')
    for key in ('checkpoint','bank','target_provenance'):
        if sha256_file(m[key])!=m[key+'_sha256']:raise ValueError(f'{key} changed')
    provenance=json.loads(Path(m['target_provenance']).read_text())
    if provenance.get('status')!='qualified' or provenance.get('partition')!='FIT':
        raise ValueError('unqualified or exposed causal targets')
    if m.get('layer')!='action_out.1' or type(m.get('row')) is not int or not 0<=m['row']<7:
        raise ValueError('restricted action-head row required')
    state=load_state_dict(m['checkpoint']);row=m['row']
    with np.load(m['bank'],allow_pickle=False) as z:
        features,target,preservation=(z[k] for k in ('features','target_delta','preservation'))
        update,fit=compile_row(features,target,preservation,ridge=m['ridge'],
            preservation_weight=m['preservation_weight'],manifest={**m,'causal_status':'qualified'})
    weight=state['action_out.1.weight'];bias=state['action_out.1.bias']
    if update.shape!=(weight.shape[1]+1,):raise ValueError('feature dimension differs from layer input')
    before=torch.cat((weight[row],bias[row:row+1])).clone()
    after=(before.double()+torch.from_numpy(update)).to(before.dtype)
    actual=after.double()-before.double()
    stats=dict(changed_entries=int(torch.count_nonzero(actual)),max_abs=float(actual.abs().max()),
               l2=float(torch.linalg.vector_norm(actual)),dtype=str(before.dtype))
    if (not torch.isfinite(after).all() or stats['changed_entries']>m['max_changed_entries']
            or stats['max_abs']>m['max_abs_delta'] or stats['l2']>m['max_l2_delta']):
        raise ValueError('actual saved-dtype update exceeds budget')
    x=np.column_stack((features,np.ones(len(features))))
    p=np.column_stack((preservation,np.ones(len(preservation))))
    stats.update(target_rmse=float(np.sqrt(np.mean((x@actual.numpy()-target)**2))),
                 preservation_rms=float(np.sqrt(np.mean((p@actual.numpy())**2))))
    output.mkdir(parents=True,exist_ok=False)
    atomic_json(output/'intent.json',dict(manifest=m,manifest_sha256=sha256_file(manifest_path)))
    try:
        weight[row]=after[:-1];bias[row]=after[-1]
        torch.save(state,output/'candidate.pt')
        restored=load_state_dict(output/'candidate.pt')
        if any(not torch.equal(v,restored[k]) for k,v in state.items()):raise ValueError('reload mismatch')
        atomic_json(output/'completion.json',dict(status='compiled_not_evaluated',fit=fit,actual_dtype=stats,
            candidate_sha256=sha256_file(output/'candidate.pt'),source_sha256=m['checkpoint_sha256'],
            native_episodes=0,repair_claim=False))
    except BaseException as exc:
        atomic_json(output/'failure.json',dict(status='incomplete',error=f'{type(exc).__name__}: {exc}'))
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('output');a=p.parse_args()
    materialize(a.manifest,a.output)
