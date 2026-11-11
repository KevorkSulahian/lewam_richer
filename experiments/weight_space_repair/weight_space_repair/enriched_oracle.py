"""Bounded baseline screening followed by frozen failure/control selection.

All outcomes remain visible. Selection is FIT-only and never uses oracle outcomes.
Reuses the exact placement oracle and rollout implementation of the prior screen.
"""
import json,time
from pathlib import Path
import numpy as np
import torch
from .checkpoints import load_state_dict,sha256_file
from .native import digest,prepare_start
from .oracle_screen import episode
from .wsp_io import atomic_json


def select_cases(rows,*,split_at=32,maximum_failures_per_half=4):
    if len({(r['source'],r['index']) for r in rows})!=len(rows):raise ValueError('duplicate baseline case')
    selected=[];pairs=[];inventory=[]
    for source in ['original','rich']:
        for half in ['fit','assessment']:
            pool=sorted([r for r in rows if r['source']==source and (r['index']<split_at)==(half=='fit')],key=lambda r:r['index'])
            eligible=[r for r in pool if r['baseline']['trigger'] is not None]
            failures=[r for r in eligible if not r['baseline']['success']]
            successes=[r for r in eligible if r['baseline']['success']]
            chosen=failures[:maximum_failures_per_half];available=successes.copy()
            inventory.append(dict(source=source,half=half,screened=len(pool),eligible_failures=[r['index'] for r in failures],eligible_successes=[r['index'] for r in successes],omitted_failures=[r['index'] for r in failures[maximum_failures_per_half:]]))
            for failure in chosen:
                selected.append(dict(source=source,index=failure['index'],half=half,role='failure'))
                match=None;distance=None
                if available:
                    def score(r):
                        a=failure['trigger_features'];b=r['trigger_features']
                        return ((a['peg_xy']-b['peg_xy'])/.01)**2+((a['height']-b['height'])/.02)**2+((failure['baseline']['trigger']-r['baseline']['trigger'])/100.)**2
                    match=min(available,key=lambda r:(score(r),r['index']));available.remove(match);distance=float(score(match))
                    selected.append(dict(source=source,index=match['index'],half=half,role='preservation'))
                pairs.append(dict(source=source,half=half,failure=failure['index'],success=None if match is None else match['index'],squared_distance=distance))
    return dict(selected=selected,pairs=pairs,inventory=inventory,selection_uses_oracle_outcomes=False)


def run(contract_path):
    from lewam.models.lewam import build_model
    from lewam.rich_supervision.square_runtime import SquareRuntime
    import h5py
    c=json.loads(Path(contract_path).read_text())
    if (c['status']!='authorized_local_frozen' or c['paid_cap_usd']!=0 or c['api_calls']!=0 or c['retries']!=0
        or len(c['cases'])!=64 or set(c['checkpoints'])!={'original','rich'} or c['maximum_episodes']!=224
        or c['maximum_actions']!=89600 or c['maximum_seconds']>28800):raise ValueError('scope mismatch')
    for p,h in c['hashes'].items():
        if sha256_file(p)!=h:raise ValueError(f'hash differs: {p}')
    root=Path(c['output']);root.mkdir(parents=True,exist_ok=False)
    atomic_json(root/'intent.json',dict(contract=c,contract_sha256=sha256_file(contract_path)))
    started=time.monotonic();runtime=None;baseline=[];rows=[];episodes=0;actions=0
    def remaining():
        left=c['maximum_seconds']-(time.monotonic()-started)
        if left<=0 or episodes>=224 or actions>=89600:raise TimeoutError('scope cap; no retry')
        return min(180,left)
    def receipt(stage,source,index,arm,outcome):
        nonlocal episodes,actions
        episodes+=1;actions+=outcome['steps']
        atomic_json(root/'progress.json',dict(stage=stage,source=source,index=index,arm=arm,episodes=episodes,actions=actions,seconds=time.monotonic()-started))
        print(json.dumps(dict(stage=stage,source=source,index=index,arm=arm,success=outcome['success'],trigger=outcome['trigger'],episodes=episodes)),flush=True)
    try:
        with h5py.File(c['dataset']) as h:
            metadata=json.loads(h['data'].attrs['env_args'])
            excluded={digest(np.asarray(d['states'][0],dtype=np.float64)) for d in h['data'].values()}
        for p in c['excluded_cases']:excluded.add(json.loads(Path(p).read_text())['state_sha256'])
        cases=[]
        for i,seeds in enumerate(c['cases']):
            remaining();case=prepare_start(metadata,seeds['environment_seed'],seeds['flow_seed'],400,root/'starts'/f'{i:03d}')
            if case['state_sha256'] in excluded:raise ValueError('duplicate/exposed start; no replacement')
            excluded.add(case['state_sha256']);cases.append(dict(index=i,partition='FIT',diagnostic_split='fit' if i<32 else 'assessment',**case))
        atomic_json(root/'split_lock.json',dict(records=cases,all_starts_frozen_before_inference=True,TEST=[],validation=[]))
        cfg=json.loads(Path(c['config']).read_text())
        def inputs(i):
            start=root/'starts'/f'{i:03d}'
            return np.load(start/'state.npy'),(start/'model.xml').read_text()
        # Complete both source baselines before selecting or running interventions.
        for source,checkpoint in c['checkpoints'].items():
            source_state=load_state_dict(checkpoint);model=build_model(cfg).cuda().eval().requires_grad_(False);model.load_state_dict(source_state,strict=True)
            for case in cases:
                i=case['index'];state,xml=inputs(i);runtime=SquareRuntime(metadata,seed=case['environment_seed'])
                out=root/f'{source}_{i:03d}'/'baseline'
                result=episode(model,cfg,runtime,xml,state,case,out,'baseline',maximum_seconds=remaining())
                receipt('screen',source,i,'baseline',result)
                stages=json.loads((out/'stages.json').read_text());t=result['trigger']
                baseline.append(dict(source=source,index=i,baseline=result,trigger_features=None if t is None else stages[t-1]))
                atomic_json(root/'baseline_rows.json',baseline);runtime.close();runtime=None
            if any(not torch.equal(v.cpu(),source_state[k]) for k,v in model.state_dict().items()):raise ValueError('source weights changed')
            del model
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
                with np.load(root/f'{source}_{i:03d}'/'baseline/trace.npz') as z:reference={k:z[k] for k in z.files}
                for arm in ['replay','oracle','release_only']:
                    result=episode(model,cfg,runtime,xml,state,case,root/f'{source}_{i:03d}'/arm,arm,reference,maximum_seconds=remaining())
                    receipt('intervene',source,i,arm,result)
                    if result['trigger']!=base['trigger']:raise ValueError('trigger changed before intervention')
                    outcomes[arm]=result
                runtime.close();runtime=None;rows.append(dict(**choice,outcomes=outcomes));atomic_json(root/'rows.json',rows)
            if any(not torch.equal(v.cpu(),source_state[k]) for k,v in model.state_dict().items()):raise ValueError('source weights changed')
            del model
        result=dict(status='complete',baseline_rows=baseline,selection=selection,rows=rows,episodes=episodes,actions=actions,seconds=time.monotonic()-started,api_calls=0,paid_usd=0)
        atomic_json(root/'completion.json',result);return result
    except BaseException as exc:
        atomic_json(root/'failure.json',dict(status='incomplete_no_retry',error=f'{type(exc).__name__}: {exc}',episodes=episodes,actions=actions));raise
    finally:
        if runtime is not None:runtime.close()
