"""Offline Square failure audit: fixed population and descriptive phase rules."""
from pathlib import Path
import numpy as np

RUN_ID='square-failure-audit-20261023-v1'
SOURCE_RUN='square-from-scratch-20261022-v1'
SCORE_RUN='square-score-20261023-v1'
SEEDS=(70007,170007)
CATEGORIES=('success','peg_region_hand_near','peg_region_then_lost','raised_near_peg_unfinished',
            'hold_lost_returned_low','raised_never_near_peg','contact_without_raise','no_sustained_grasp_or_raise')
LABELS=dict(zip(CATEGORIES,('Completed','Peg region; hand stayed near','Peg region reached, then lost',
    'Raised and approached peg; unfinished','Lost hold and returned low, away from peg',
    'Raised; never reached peg window','Finger contact; no 4 cm raise','No sustained grasp or 4 cm raise')))
COLORS=('#42657e','#b8862b','#ad655c','#c59b66','#b8663d','#8f87a6','#74969a','#a9b5bc')

def output_root(storage):return Path(storage)/'results/rich_supervision/modal'/RUN_ID

def max_streak(values):
    best=current=0
    for flag in values:
        current=current+1 if flag else 0;best=max(best,current)
    return best

def classify(flags,height,near_xy,*,lift=.04):
    """Exclusive observed endpoint/stage, not an identified causal mechanism.

    flags: native two-finger grasp, native on_peg, native hand retreat, native success.
    height: nut-root height minus its saved initial height. near_xy: native3cm XY window.
    """
    f=np.asarray(flags);h=np.asarray(height);near=np.asarray(near_xy)
    if f.dtype!=bool or f.ndim!=2 or f.shape[1]!=4 or not len(f) or h.shape!=(len(f),) or near.shape!=h.shape or not np.isfinite(h).all():
        raise ValueError('Invalid phase trace')
    if f[:,3].any():return 'success'
    if f[:,1].any():return 'peg_region_hand_near' if f[-1,1] and not f[-1,2] else 'peg_region_then_lost'
    raised=h>=lift
    if raised.any():
        if np.any(raised&near):return 'raised_near_peg_unfinished'
        if max_streak(f[:,0])>=3 and len(f)>=10 and np.all(h[-10:]<=.01) and not f[-10:,0].any():return 'hold_lost_returned_low'
        return 'raised_never_near_peg'
    return 'contact_without_raise' if max_streak(f[:,0])>=3 else 'no_sustained_grasp_or_raise'

def action_changes(actions,execute,limit=100):
    actions=np.asarray(actions)[:limit]
    if actions.ndim!=2 or actions.shape[1]!=7 or len(actions)<2 or not np.isfinite(actions).all():
        raise ValueError('Invalid saved action trace')
    change=np.linalg.norm(np.diff(actions[:,:3],axis=0),axis=1)
    boundary=np.arange(1,len(actions))%execute==0
    return dict(steps=len(actions),translation_change_mean=float(change.mean()),
        rotation_change_mean=float(np.linalg.norm(np.diff(actions[:,3:6],axis=0),axis=1).mean()),
        plan_boundary_translation_change=float(change[boundary].mean()) if boundary.any() else None,
        within_plan_translation_change=float(change[~boundary].mean()) if (~boundary).any() else None,
        gripper_sign_changes=int(np.sum(np.diff(np.sign(actions[:,6]))!=0)))
