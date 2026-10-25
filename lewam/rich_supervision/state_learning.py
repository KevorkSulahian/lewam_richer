"""Pure contracts for a tiny paired learning check. No cloud/Torch imports."""
import numpy as np
from .splits import validate_split,content_hash
from .transforms import stable_seed

RUN_ID='state-information-learning-smoke-v1'
ARMS=('image_only','image_state')
UPDATES=128
BATCH_SIZE=8
WINDOWS_PER_EPISODE=4
FIT_GROUPS=4
HOLDOUT_GROUPS=2


def select_adaptation_groups(split,seed=20261025):
    validate_split(split);train=set(split['partitions']['train'])
    groups=[tuple(sorted(g)) for g in split['groups'] if set(g)<=train]
    groups=sorted(groups,key=lambda g:(stable_seed(seed,g,'state-learning-groups'),g))
    if len(groups)<FIT_GROUPS+HOLDOUT_GROUPS:raise ValueError('Insufficient complete TRAIN groups')
    fit=groups[:FIT_GROUPS];holdout=groups[FIT_GROUPS:FIT_GROUPS+HOLDOUT_GROUPS]
    record=dict(run_id=RUN_ID,source_split_sha256=split['sha256'],selection_seed=seed,
        fit_groups=[list(g) for g in fit],holdout_groups=[list(g) for g in holdout],
        fit_episodes=sorted(x for g in fit for x in g),holdout_episodes=sorted(x for g in holdout for x in g),
        validation_or_test_used=False,pretrained_source_has_seen_both_groups=True,
        holdout_scope='Held out from this tiny adaptation fit, not from source pretraining')
    if set(record['fit_episodes'])&set(record['holdout_episodes']):raise ValueError('Adaptation leakage')
    record['sha256']=content_hash(record)
    return record


def window_starts(length):
    if not isinstance(length,(int,np.integer)) or isinstance(length,bool) or length<10:raise ValueError('Need enough real history/action rows')
    rows=np.linspace(1,length-6,WINDOWS_PER_EPISODE).astype(np.int64)
    if len(set(rows.tolist()))!=WINDOWS_PER_EPISODE:raise ValueError('Windows must be distinct')
    return rows


def action_window(actions,start):
    if not isinstance(start,(int,np.integer)) or isinstance(start,bool):raise ValueError('Window start must be an integer')
    actions=np.asarray(actions,dtype=np.float32)
    if actions.ndim!=2 or actions.shape[1]!=7 or not np.isfinite(actions).all() or not 1<=start<=len(actions)-6:raise ValueError('Invalid action window')
    target=np.zeros((10,7),np.float32);valid=np.zeros(10,np.float32)
    # Match native last-frame terminal convention: last raw row is not a target.
    count=min(10,len(actions)-1-start);target[:count]=actions[start:start+count];valid[:count]=1
    return target,valid


def batch_indices(count,step,seed=7):
    if not isinstance(count,(int,np.integer)) or isinstance(count,bool) or count<1 or isinstance(step,bool) or not isinstance(step,int) or not 0<=step<UPDATES:raise ValueError('Invalid matched update')
    generator=np.random.default_rng(stable_seed(seed,step,'state-learning-batch'))
    return generator.choice(count,size=min(BATCH_SIZE,count),replace=False)


def summarize_learning(arms):
    if set(arms)!=set(ARMS):raise ValueError('Both matched arms required, including failures')
    summary={}
    for arm in ARMS:
        values=arms[arm]
        for name in ('train_before','train_after','adaptation_holdout_before','adaptation_holdout_after'):
            if not np.isfinite(values[name]) or values[name]<0:raise ValueError('Invalid offline loss')
        before=values['train_before'];summary[arm]=dict(train_fractional_reduction=(before-values['train_after'])/max(before,1e-12),
            adaptation_holdout_change=values['adaptation_holdout_after']-values['adaptation_holdout_before'])
    return dict(status='offline_learning_check_only',arms=summary,
        image_state_minus_image_only_holdout_loss=arms['image_state']['adaptation_holdout_after']-arms['image_only']['adaptation_holdout_after'],
        improved_task_success_established=False,universal_no_information_benefit_proved=False,
        automatic_next_stage=False)


def validate_compute_approval(approval):
    """Reject absent, reused or broader spending authority before any submission."""
    required=dict(run_id=RUN_ID,status='approved',user_explicitly_approved=True,
        budget_usd=.25,cpu_only=True,cpu_cores=8,memory_gib=16,
        execution_seconds=900,startup_seconds=600,gpu_allowed=False,
        updates_per_arm=UPDATES,retries_allowed=0,simulator_actions_allowed=0,
        deployable_checkpoints_allowed=False,automatic_next_stage=False)
    if any(approval.get(key)!=value or type(approval.get(key)) is not type(value)
           for key,value in required.items()):
        raise ValueError('Fresh explicit $0.25 CPU-learning approval with exact bounds is required')
    return None
