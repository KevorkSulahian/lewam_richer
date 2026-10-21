"""Fixed contracts for preservation, broader verified recoveries and replicas."""
import hashlib
import numpy as np
from .recovery import FAILURE_NAMES,expert_gate,require_training_episode
from .self_recovery import paired_gate
from .recovery_fitting import qualifying_records

RUN_ID='preserve-expand-20261021-v1'
LOCATION_RUN='recovery-location-fullpass-20261021-v2'
RECOVERY_RUN='self-recovery-20261021-v1'
FLOW_SEEDS=(70007,170007)
FIT_SEEDS=(0,1,7)
ARMS=('recovery','combined')
ANCHOR_WEIGHT=5.
PASSES=10
MINIMUM_RECOVERY_DEMOS=20
NEW_SOURCE_DEMOS=40


def changed_cases(outcomes):
    result=[]
    for seed in FLOW_SEEDS:
        base=outcomes[f'frozen_{seed}'];candidate=outcomes[f'combined_{seed}']
        assert base['episode_ids']==candidate['episode_ids']
        for i,(a,b) in enumerate(zip(base['episode_successes'],candidate['episode_successes'])):
            if a!=b:result.append(dict(seed=seed,index=i,episode_id=base['episode_ids'][i],direction='gained' if b else 'lost'))
    return result


def collection_plan(split,phases,target):
    if target not in FAILURE_NAMES:raise ValueError('Unrecognized descriptive failure stage')
    excluded=set(sorted(split['partitions']['train'])[:8])
    channel=('tool_hanging' if target=='hanging_incomplete' else 'tool_finger_contact' if target=='never_tool_grasp' else 'assembled')
    candidates=[key for key in split['partitions']['train'] if key not in excluded and phases[key]['positive_steps'][channel]]
    candidates.sort(key=lambda key:hashlib.sha256(f'preserve-expand-source-v1/{key}'.encode()).hexdigest())
    selected=candidates[:NEW_SOURCE_DEMOS];assert len(selected)==NEW_SOURCE_DEMOS
    rows=[]
    for index,key in enumerate(selected):
        ep=require_training_episode(split,key);positive=phases[key]['positive_steps']
        channel=('tool_hanging' if target=='hanging_incomplete' else 'tool_finger_contact' if target=='never_tool_grasp' else 'assembled')
        steps=positive[channel]
        if not steps:raise ValueError(f'No demonstrated support for stage {channel}: {key}')
        start=max(0,steps[0]-(30 if target=='never_tool_grasp' else 60))
        for seed in FLOW_SEEDS:
            for perturbed in (False,True):
                rows.append(dict(episode_id=key,index=index,flow_seed=seed,perturbed=perturbed,start_step=start,
                    budget=min(800,2*(ep['length']-start)+120),label=f'{key}_{seed}_{"disturbed" if perturbed else "control"}'))
    return rows


def expanded_gate(records):
    paired_gate(records)
    return expert_gate(records,minimum=MINIMUM_RECOVERY_DEMOS)


def canonical_fit_label(regime,arm,seed):
    if regime not in ('preserve','expanded') or arm not in ARMS or seed not in FIT_SEEDS or (regime=='preserve' and seed!=7):
        raise ValueError('Undeclared fit')
    return f'{regime}_{arm}_s{seed}'


def fit_labels():
    return [canonical_fit_label('preserve',a,7) for a in ARMS]+[canonical_fit_label('expanded',a,s) for s in FIT_SEEDS for a in ARMS]


def pipeline_stages():
    rows=[]
    def add(label,kind,limit,**fields):rows.append(dict(label=label,kind=kind,limit_seconds=limit,**fields))
    def pair(regime,seed):
        for arm in ARMS:add(canonical_fit_label(regime,arm,seed),'fit',1700,regime=regime,arm=arm,seed=seed)
        add(f'verify_{regime}_s{seed}','weights',480,regime=regime,seed=seed)
        for arm in ARMS:
            for noise in FLOW_SEEDS:add(f'{canonical_fit_label(regime,arm,seed)}_n{noise}','evaluation',1140,fit_label=canonical_fit_label(regime,arm,seed),flow_seed=noise)
    pair('preserve',7)
    for shard in (0,1):add(f'collect_{shard}','collection',2260,shard=shard)
    add('verify_sources','sources',480)
    add('prepare_expanded','preparation',1380)
    for seed in FIT_SEEDS:pair('expanded',seed)
    return rows


def reserved_resource_proxy():
    gpu=sum(r['limit_seconds']+90 for r in pipeline_stages() if r['kind'] not in ('weights','sources'))
    cpu=sum(r['limit_seconds']+90 for r in pipeline_stages() if r['kind'] in ('weights','sources'))
    return dict(gpu_stage_seconds=gpu,resource_proxy_usd_not_invoice=(gpu+2400)*.00085992+cpu*(4*.0000131+8*.00000222)+43200*(.0000131+2*.00000222),
        exclusions='Build/startup/storage/egress; retained proxy, not current-price invoice')
