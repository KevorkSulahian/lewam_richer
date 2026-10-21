"""CPU-only independent source/fit verification; never submits compute."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.preservation_study import RUN_ID,LOCATION_RUN,RECOVERY_RUN,ARMS,expanded_gate,canonical_fit_label
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.recovery_fitting import qualifying_records
from lewam.rich_supervision.self_recovery import paired_gate,validate_trace
from lewam.rich_supervision.replay import array_sha256
from lewam.rich_supervision.coverage import episode_seed


def verify_sources(storage,root):
    import h5py
    import hdf5plugin
    from scripts.rich.report_improvements import frame_count
    split=json.loads((storage/'q/q-prepare-20261019-v4/split.json').read_text());inventory={r['episode_id']:r for r in split['episodes']}
    from lewam.rich_supervision.finetuning import SOURCE_SHA256
    assert file_sha256(storage/'datasets/toolhang.h5')==split['dataset_sha256']
    audit=json.loads((root/'audit/summary.json').read_text());assert file_sha256(root/'audit/collection_plan.json')==audit['collection_plan_sha256']
    plan=json.loads((root/'audit/collection_plan.json').read_text());assert len(plan)==160
    records=[];source_files={};new_records=[]
    old_root=storage/'results/rich_supervision/modal'/RECOVERY_RUN/'self_recovery_v2'
    old_manifest=json.loads((ROOT/'experiments/rich_supervision/SELF_RECOVERY_FIT.json').read_text())
    assert file_sha256(storage/old_manifest['verification_relative_path'])==old_manifest['verification_sha256']
    old=json.loads((storage/old_manifest['verification_relative_path']).read_text())['records'];records.extend(old)
    for row in old:source_files[row['label']]=old_root/'feasibility'
    for shard in (0,1):
        folder=root/'sources'/f'shard{shard}';summary=json.loads((folder/'summary.json').read_text());rows=summary['records']
        expected=[r for r in plan if r['index']//20==shard];assert len(rows)==len(expected)==80
        assert summary['checkpoint_sha256']==SOURCE_SHA256 and summary['split_sha256']==split['sha256'] and summary['dataset_sha256']==split['dataset_sha256']
        for row,case in zip(rows,expected):assert all(row[k]==v for k,v in case.items())
        assert summary['source_sha256']==file_sha256(ROOT/'scripts/rich/collect_preservation.py')
        new_records.extend(rows);records.extend(rows)
        for row in rows:source_files[row['label']]=folder
    assert len({r['episode_id'] for r in new_records})==40
    assert not {r['episode_id'] for r in new_records}&{r['episode_id'] for r in old}
    receipts=[];noise={}
    with h5py.File(storage/'datasets/toolhang.h5','r') as h:
        for row in new_records:
            assert row['episode_id'] in split['partitions']['train'];folder=source_files[row['label']];label=row['label']
            for suffix,key in [('.npz','trace_sha256'),('.mp4','video_sha256'),('_noise.json','noise_sha256')]:assert file_sha256(folder/f'{label}{suffix}')==row[key]
            with np.load(folder/f'{label}.npz') as trace:
                assert validate_trace(trace,row['perturbed'])==row['native_success']
                episode=inventory[row['episode_id']];expected=np.asarray(h['state'][episode['offset']+row['start_step']])
                assert np.array_equal(trace['states'][0],trace['start_state']) and np.array_equal(trace['start_state'],expected)
                assert array_sha256(trace['start_state'])==row['start_state_sha256'] and array_sha256(trace['rgb'][0])==row['initial_rgb_sha256']
                assert np.array_equal(trace['actions'],np.clip(trace['raw_actions'],-1,1)) and len(trace['actions'])==row['steps']
                assert np.count_nonzero(trace['actions']!=trace['raw_actions'])==row['clipped_components']
                assert np.isclose(np.abs(trace['actions']).max(),row['max_action_absolute'])
                assert bool(trace['native_success'].any())==row['ever_native_success']
                assert row['success_before_correction']==(bool(trace['native_success'][:4].any()) if row['perturbed'] else False)
                expected_draws=(len(trace['actions'])-(4 if row['perturbed'] else 0)+4)//5
            draws=json.loads((folder/f'{label}_noise.json').read_text());assert len(draws)==expected_draws
            assert draws[0]['history_pad']==[[True,False]] and all(d['history_pad']==[[False,False]] for d in draws[1:])
            for i,d in enumerate(draws):assert d['seed']==episode_seed(f"{row['episode_id']}/start-{row['start_step']}",row['flow_seed'],i)
            noise[label]=draws;assert frame_count(folder/f'{label}.mp4')>1
            receipts.append(dict(label=label,trace_sha256=row['trace_sha256'],video_sha256=row['video_sha256'],noise_sha256=row['noise_sha256']))
    for row in new_records:
        if not row['perturbed']:continue
        control=next(c for c in new_records if not c['perturbed'] and (c['episode_id'],c['flow_seed'],c['start_step'])==(row['episode_id'],row['flow_seed'],row['start_step']))
        assert control['initial_rgb_sha256']==row['initial_rgb_sha256']
        a,b=noise[row['label']],noise[control['label']];count=min(len(a),len(b))
        assert [(d['seed'],d['noise_sha256']) for d in a[:count]]==[(d['seed'],d['noise_sha256']) for d in b[:count]]
    gate=expanded_gate(records);accepted=[]
    for row in qualifying_records(records):accepted.append(dict(**row,trace_path=str(source_files[row['label']]/f"{row['label']}.npz")))
    assert {r['label'] for r in accepted if r['episode_id'] in {x['episode_id'] for x in old}}=={x[0] for x in old_manifest['accepted_traces']}
    result=dict(status='passed' if gate['passed'] else 'coverage_gate_failed',run_id=RUN_ID,gate=gate,accepted=accepted,
        new_attempts=160,new_source_demos=40,accepted_traces=len(accepted),accepted_action_rows=sum(r['steps']-4 for r in accepted),
        records=records,verified_new_files=receipts,all_sources_train_only=True,test_evaluated=False,source_sha256=file_sha256(Path(__file__)))
    atomic_json(root/'source_verification.json',result);return result


def verify_pair(storage,root,regime,seed):
    import torch
    from lewam.rich_supervision.recovery_location import trainable,pass_order,check_coverage,action_windows
    from lewam.rich_supervision.finetuning import SOURCE_POLICY,SOURCE_SHA256
    from lewam.rich_supervision.reproducibility import state_hash
    torch.set_num_threads(4)
    source=storage/'checkpoints'/SOURCE_POLICY;assert file_sha256(source/'lewam_best.pt')==SOURCE_SHA256
    initial=torch.load(source/'lewam_best.pt',map_location='cpu',weights_only=True)
    prepared=(storage/'results/rich_supervision/modal'/LOCATION_RUN/'recovery_location/prepared' if regime=='preserve' else root/'prepared')
    prep=json.loads((prepared/'summary.json').read_text());outcomes={};entries={}
    for arm in ARMS:
        label=canonical_fit_label(regime,arm,seed);folder=root/'fits'/label;entry=json.loads((folder/'summary.json').read_text());entries[arm]=entry
        assert entry['status']=='passed' and entry['fit_seed']==seed and entry['anchor_weight']==5.
        checkpoint=storage/'checkpoints'/entry['policy'];assert file_sha256(checkpoint/'lewam_best.pt')==entry['sha256']
        assert (checkpoint/'lewam_config.json').read_bytes()==(source/'lewam_config.json').read_bytes()
        final=torch.load(checkpoint/'lewam_best.pt',map_location='cpu',weights_only=True);assert set(initial)==set(final)
        changed=[n for n,v in initial.items() if not torch.equal(v,final[n])]
        assert all(trainable(n) for n in changed) and any(n.startswith('encoder.trunk.7.') for n in changed) and any('action' in n for n in changed)
        assert all(torch.isfinite(v).all() for v in final.values())
        for n,v in initial.items():
            if any(x in n for x in ('running_mean','running_var','num_batches_tracked')) or not trainable(n):assert torch.equal(v,final[n])
        seen=np.load(folder/'exposures.npy');coverage=check_coverage(seen,10);assert len(seen)==prep['train_action_rows']
        updates=((len(seen)+63)//64)*10;assert entry['updates']==updates
        gradients=json.loads((folder/'gradients.json').read_text());assert len(gradients)==updates
        for step,row in enumerate(gradients,1):
            assert row['step']==step and np.isfinite([row[k] for k in ('base','anchor','location','gradient_norm','head_gradient_norm')]).all()
            if arm=='combined':
                assert row['caps']['weight']>0
                for group in ('encoder','projector'):assert 0<row['caps'][group]['weighted_ratio']<=.100001
            else:assert row['caps']['policy_gradient_contribution']==0
        orders=[hashlib.sha256(pass_order(len(seen),e,seed=seed).astype('<i8').tobytes()).hexdigest() for e in range(10)]
        assert entry['order_hashes']==orders
        passes=json.loads((folder/'pass_checkpoints.json').read_text());assert [r['completed_passes'] for r in passes]==list(range(1,11))
        for record in passes:assert file_sha256(folder/record['path'])==record['sha256']
        resume=torch.load(folder/'resume_pass10.pt',map_location='cpu',weights_only=False)
        assert [g['lr'] for g in resume['optimizer']['param_groups']]==[1e-5,1e-6]
        assert [g['lr'] for g in resume['head_optimizer']['param_groups']]==[1e-3]
        assert resume['completed_passes']==10 and np.array_equal(resume['exposures'],seen)
        assert state_hash(resume['model'])==state_hash(final);del resume
        outcomes[arm]=dict(checkpoint_sha256=entry['sha256'],changed_names=changed,coverage=coverage,updates=updates,gradient_stream_sha256=file_sha256(folder/'gradients.json'),all_pass_checkpoint_hashes_verified=True)
    assert entries['recovery']['order_hashes']==entries['combined']['order_hashes'] and entries['recovery']['initial_head_state_sha256']==entries['combined']['initial_head_state_sha256']
    a=json.loads((root/'fits'/canonical_fit_label(regime,'recovery',seed)/'history.json').read_text())[0]
    b=json.loads((root/'fits'/canonical_fit_label(regime,'combined',seed)/'history.json').read_text())[0];assert a==b
    assert entries['recovery']['preparation_summary_sha256']==entries['combined']['preparation_summary_sha256']==file_sha256(prepared/'summary.json')
    # Exact cached action/window verification independent of the fitter.
    import h5py
    import hdf5plugin
    ep=json.loads((prepared/'episodes.json').read_text());split=json.loads((storage/'q/q-prepare-20261019-v4/split.json').read_text());inventory={e['episode_id']:e for e in split['episodes']}
    target=np.load(prepared/'targets.npz')['actions'];cfg=json.loads((source/'lewam_config.json').read_text());mean=np.asarray(cfg['action_mean'],np.float32);std=np.asarray(cfg['action_std'],np.float32)
    accepted={r['label']:r for r in json.loads((root/'source_verification.json').read_text())['accepted']} if regime=='expanded' else {}
    with h5py.File(storage/'datasets/toolhang.h5','r') as h:
        for e in ep:
            if e['partition']=='recovery':
                path=Path(accepted[e['identity']]['trace_path']) if regime=='expanded' else storage/'results/rich_supervision/modal'/RECOVERY_RUN/'self_recovery_v2/feasibility'/f"{e['identity']}.npz"
                with np.load(path) as trace:raw=trace['actions'][4:].astype(np.float32)
            else:
                row=inventory[e['identity']];assert e['identity'] in split['partitions'][e['partition']]
                raw=np.asarray(h['action'][row['offset']:row['offset']+row['length']-1],np.float32)
            start=e['image_offset'];assert np.array_equal(target[start:start+len(raw)],(raw-mean)/std)
    expected=action_windows([e for e in ep if e['partition']!='validation'])
    with np.load(prepared/'windows.npz') as windows:
        for key in windows.files:assert np.array_equal(windows[key],expected[key])
    result=dict(status='passed',regime=regime,fit_seed=seed,outcomes=outcomes,shared_initial_validation_and_orders_exact=True,every_action_and_window_exact=True,source_sha256=file_sha256(Path(__file__)))
    atomic_json(root/f'verification_{regime}_s{seed}.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True);p.add_argument('--stage',choices=['sources','weights'],required=True)
    p.add_argument('--regime',choices=['preserve','expanded']);p.add_argument('--seed',type=int);args=p.parse_args();root=args.storage/'results/rich_supervision/modal'/RUN_ID
    result=verify_sources(args.storage,root) if args.stage=='sources' else verify_pair(args.storage,root,args.regime,args.seed)
    print(json.dumps(dict(status=result['status'])),flush=True)


if __name__=='__main__':main()
