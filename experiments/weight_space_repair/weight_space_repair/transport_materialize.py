"""Materialize restricted X/Y affine-row candidates from an eligible FIT bank.

This entry point never collects targets or runs native evaluation. A real frozen
manifest must bind target provenance, split lock and causal qualification receipt.
"""
import json
from pathlib import Path
import numpy as np
import torch
from .checkpoints import load_state_dict, sha256_file
from .wsp_io import atomic_json
from .target_compiler import compile_row
from .lp_target_compiler import compile_lp_row


def materialize(manifest_path, output):
    manifest_path=Path(manifest_path);m=json.loads(manifest_path.read_text())
    if m.get('status')!='authorized_frozen' or m.get('partition')!='FIT' or m.get('rows')!=[0,1]:
        raise ValueError('frozen FIT-only X/Y manifest required')
    for key in ('checkpoint','bank','target_provenance','split_lock','causal_receipt'):
        if sha256_file(m[key])!=m[key+'_sha256']:raise ValueError(f'{key} changed')
    provenance=json.loads(Path(m['target_provenance']).read_text())
    split=json.loads(Path(m['split_lock']).read_text())
    causal=json.loads(Path(m['causal_receipt']).read_text())
    if (provenance.get('partition')!='FIT' or provenance.get('status')!='qualified'
            or causal.get('status')!='qualified' or causal.get('source_sha256')!=m['checkpoint_sha256']):
        raise ValueError('unqualified targets or wrong source')
    ids=provenance.get('physical_start_ids',[])
    if (not ids or len(set(ids))!=len(ids) or not set(ids)<=set(split.get('FIT',[]))
            or set(ids)&set(split.get('exposed',[])+split.get('validation',[])+split.get('TEST',[]))):
        raise ValueError('targets overlap exposed/held-out starts or lack FIT membership')
    if provenance.get('bank_sha256')!=m['bank_sha256'] or provenance.get('split_lock_sha256')!=m['split_lock_sha256']:
        raise ValueError('target provenance does not bind bank/split')
    with np.load(m['bank'],allow_pickle=False) as z:
        x,y,p=[z[k] for k in ('features','target_delta','preservation')]
    if y.shape!=(len(x),2):raise ValueError('two target coordinates required')
    state=load_state_dict(m['checkpoint']);source={k:v.clone() for k,v in state.items()}
    w=state['action_out.1.weight'];b=state['action_out.1.bias']
    if w.shape[0]!=7 or b.shape!=(7,) or x.shape[1]!=w.shape[1]:raise ValueError('head shape differs')
    fits=[];actuals=[]
    for row in [0,1]:
        args=dict(manifest={**m,'causal_status':'qualified'})
        if m['method']=='lp':
            update,fit=compile_lp_row(x,y[:,row],p,**args,**m['solver'])
        elif m['method']=='ridge':
            update,fit=compile_row(x,y[:,row],p,**args,**m['solver'])
        elif m['method']=='bias':
            # Mean target correction, fixed simple baseline; no validation tuning.
            update=np.r_[np.zeros(w.shape[1]),np.mean(y[:,row])];fit=dict(method='target_mean_bias')
        else:raise ValueError('unknown compiler')
        before=torch.cat([w[row],b[row:row+1]])
        after=(before.double()+torch.from_numpy(update)).to(before.dtype)
        actual=(after.double()-before.double()).numpy()
        if not torch.isfinite(after).all():raise ValueError('nonfinite saved-dtype candidate')
        w[row]=after[:-1];b[row]=after[-1];actuals.append(actual)
        xa=np.column_stack([x,np.ones(len(x))]);pa=np.column_stack([p,np.ones(len(p))])
        fits.append(dict(row=row,fit=fit,saved_dtype_target_rmse=float(np.sqrt(np.mean((xa@actual-y[:,row])**2))),
                         saved_dtype_preservation_rms=float(np.sqrt(np.mean((pa@actual)**2)))))
    delta=np.asarray(actuals)
    stats=dict(changed_entries=int(np.count_nonzero(delta)),max_abs=float(np.max(np.abs(delta))),l2=float(np.linalg.norm(delta)))
    if (stats['changed_entries']>m['max_changed_entries'] or stats['max_abs']>m['max_abs_delta'] or stats['l2']>m['max_l2_delta']):
        raise ValueError('actual saved-dtype edit exceeds budget')
    for key in state:
        if key not in ['action_out.1.weight','action_out.1.bias'] and not torch.equal(state[key],source[key]):
            raise ValueError('unselected tensor changed')
    for key in ['action_out.1.weight','action_out.1.bias']:
        if not torch.equal(state[key][2:],source[key][2:]):raise ValueError('unselected row changed')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    atomic_json(output/'intent.json',dict(manifest=m,manifest_sha256=sha256_file(manifest_path)))
    try:
        torch.save(state,output/'candidate.pt');restored=load_state_dict(output/'candidate.pt')
        if any(not torch.equal(v,restored[k]) for k,v in state.items()):raise ValueError('reload differs')
        result=dict(status='compiled_not_evaluated',source_sha256=m['checkpoint_sha256'],
            candidate_sha256=sha256_file(output/'candidate.pt'),fits=fits,actual_dtype=stats,
            unchanged_other_tensors_and_rows=True,native_episodes=0,repair_claim=False)
        atomic_json(output/'completion.json',result);return result
    except BaseException as exc:
        atomic_json(output/'failure.json',dict(error=f'{type(exc).__name__}: {exc}'));raise

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('output');a=p.parse_args()
    materialize(a.manifest,a.output)
