"""Explicitly amended continuation: never repeat completed or ambiguous episodes.

All outcomes remain visible. Selection is FIT-only and never uses oracle outcomes.
Reuses the exact placement oracle and rollout implementation of the prior screen.
"""
import json,time
from pathlib import Path
import numpy as np
import torch
from .checkpoints import load_state_dict,sha256_file
from .oracle_screen import episode
from .wsp_io import atomic_json


from .enriched_oracle import select_cases


def remaining_schedule(prior_rows, requested):
    completed={(r['source'],r['index']) for r in prior_rows}
    if len(prior_rows)!=34 or completed!={('original',i) for i in range(34)}:
        raise ValueError('verified completed scope differs')
    expected={(s,i) for s in ['original','rich'] for i in range(64)}-completed-{('original',34)}
    keys={(r['source'],r['index']) for r in requested}
    if len(requested)!=93 or keys!=expected:
        raise ValueError('remaining scope differs; completed/ambiguous cases forbidden')
    return keys


def run(contract_path):
    from lewam.models.lewam import build_model
    from lewam.rich_supervision.square_runtime import SquareRuntime
    import h5py
    c=json.loads(Path(contract_path).read_text())
    if (c['status']!='authorized_local_frozen' or c['paid_cap_usd']!=0 or c['api_calls']!=0 or c['retries']!=0
        or c.get('execution_enabled') is not True or len(c['remaining_cases'])!=93 or set(c['checkpoints'])!={'original','rich'} or c['maximum_episodes']!=189
        or c['maximum_actions']!=75600 or c['maximum_seconds']>21600):raise ValueError('scope mismatch')
    for p,h in c['hashes'].items():
        if sha256_file(p)!=h:raise ValueError(f'hash differs: {p}')
    root=Path(c['output']);root.mkdir(parents=True,exist_ok=False)
    atomic_json(root/'intent.json',dict(contract=c,contract_sha256=sha256_file(contract_path)))
    started=time.monotonic();runtime=None;baseline=[];rows=[];episodes=0;actions=0
    def remaining():
        left=c['maximum_seconds']-(time.monotonic()-started)
        if left<=0 or episodes>=189 or actions>=75600:raise TimeoutError('scope cap; no retry')
        return min(180,left)
    def receipt(stage,source,index,arm,outcome):
        nonlocal episodes,actions
        episodes+=1;actions+=outcome['steps']
        atomic_json(root/'progress.json',dict(stage=stage,source=source,index=index,arm=arm,episodes=episodes,actions=actions,seconds=time.monotonic()-started))
        print(json.dumps(dict(stage=stage,source=source,index=index,arm=arm,success=outcome['success'],trigger=outcome['trigger'],episodes=episodes)),flush=True)
    try:
        prior=Path(c['prior_output'])
        with h5py.File(c['dataset']) as h:metadata=json.loads(h['data'].attrs['env_args'])
        cases=json.loads((prior/'split_lock.json').read_text())['records']
        assert len(cases)==64 and [v['index'] for v in cases]==list(range(64))
        prior_rows=json.loads((prior/'baseline_rows.json').read_text())
        assert len(prior_rows)==34
        for row in prior_rows:
            baseline.append(dict(**row,baseline_directory=str(prior/f"{row['source']}_{row['index']:03d}"/'baseline')))
        atomic_json(root/'baseline_rows.json',baseline)
        atomic_json(root/'split_lock.json',dict(records=cases,all_starts_frozen_before_inference=True,TEST=[],validation=[],prior_split_sha256=sha256_file(prior/'split_lock.json')))
        unknown=prior/'original_034/baseline'
        if not (unknown/'intent.json').exists() or (unknown/'outcome.json').exists():raise ValueError('ambiguous case status changed')
        remaining_keys=remaining_schedule(prior_rows,c['remaining_cases'])
        cfg=json.loads(Path(c['config']).read_text())
        def inputs(i):
            start=prior/'starts'/f'{i:03d}'
            return np.load(start/'state.npy'),(start/'model.xml').read_text()
        # Complete both source baselines before selecting or running interventions.
        for source,checkpoint in c['checkpoints'].items():
            source_state=load_state_dict(checkpoint);model=build_model(cfg).cuda().eval().requires_grad_(False);model.load_state_dict(source_state,strict=True)
            for case in cases:
                i=case['index']
                if (source,i) not in remaining_keys:continue
                state,xml=inputs(i);runtime=SquareRuntime(metadata,seed=case['environment_seed'])
                out=root/f'{source}_{i:03d}'/'baseline'
                result=episode(model,cfg,runtime,xml,state,case,out,'baseline',maximum_seconds=remaining())
                receipt('screen',source,i,'baseline',result)
                stages=json.loads((out/'stages.json').read_text());t=result['trigger']
                baseline.append(dict(source=source,index=i,baseline=result,trigger_features=None if t is None else stages[t-1],baseline_directory=str(out)))
                atomic_json(root/'baseline_rows.json',baseline);runtime.close();runtime=None
            if any(not torch.equal(v.cpu(),source_state[k]) for k,v in model.state_dict().items()):raise ValueError('source weights changed')
            del model
        if len(baseline)!=127:raise ValueError('completed baseline inventory differs')
        selection=select_cases(baseline)
        if len(selection['selected'])>32:raise ValueError('selection exceeds cap')
        atomic_json(root/'selection.json',selection)
        atomic_json(root/'selection_lock.json',dict(selection_sha256=sha256_file(root/'selection.json'),baseline_rows_sha256=sha256_file(root/'baseline_rows.json'),intervention_episodes=0))
        lookup={(r['source'],r['index']):r for r in baseline}
        for source,checkpoint in c['checkpoints'].items():
            source_state=load_state_dict(checkpoint);model=build_model(cfg).cuda().eval().requires_grad_(False);model.load_state_dict(source_state,strict=True)
            for choice in selection['selected']:
                if choice['source']!=source:continue
                i=choice['index'];case=cases[i];state,xml=inputs(i);runtime=SquareRuntime(metadata,seed=case['environment_seed'])
                base=lookup[source,i]['baseline'];outcomes=dict(baseline=base)
                with np.load(Path(lookup[source,i]['baseline_directory'])/'trace.npz') as z:reference={k:z[k] for k in z.files}
                for arm in ['replay','oracle','release_only']:
                    result=episode(model,cfg,runtime,xml,state,case,root/f'{source}_{i:03d}'/arm,arm,reference,maximum_seconds=remaining())
                    receipt('intervene',source,i,arm,result)
                    if result['trigger']!=base['trigger']:raise ValueError('trigger changed before intervention')
                    outcomes[arm]=result
                runtime.close();runtime=None;rows.append(dict(**choice,baseline_directory=lookup[source,i]['baseline_directory'],outcomes=outcomes));atomic_json(root/'rows.json',rows)
            if any(not torch.equal(v.cpu(),source_state[k]) for k,v in model.state_dict().items()):raise ValueError('source weights changed')
            del model
        result=dict(status='amended_complete_one_unscored',unscored=[dict(source='original',index=34,status='unknown_not_retried')],prior_completed_episodes=34,unknown_episode_budget_debit=1,unknown_action_budget_debit=400,baseline_rows=baseline,selection=selection,rows=rows,episodes=episodes,actions=actions,seconds=time.monotonic()-started,api_calls=0,paid_usd=0)
        atomic_json(root/'completion.json',result);return result
    except BaseException as exc:
        atomic_json(root/'failure.json',dict(status='incomplete_no_retry',error=f'{type(exc).__name__}: {exc}',episodes=episodes,actions=actions));raise
    finally:
        if runtime is not None:runtime.close()
