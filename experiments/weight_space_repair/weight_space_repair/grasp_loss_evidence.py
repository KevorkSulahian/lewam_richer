"""Saved-data-only, post-action-aligned grasp-loss evidence for discovery traces.

No simulator, model, API or hidden-state decoding. Geometry columns are from the
hash-pinned native extractor: nut-minus-peg XYZ, hand-minus-nut XYZ (meters),
relative tilt and square-symmetric yaw (degrees). Contact forces/aperture absent.
"""
import numpy as np


def loss_indices(flags, height, *, lift=.04, streak=3):
    flags=np.asarray(flags);height=np.asarray(height)
    if flags.dtype!=bool or flags.ndim!=2 or flags.shape[1]!=4 or height.shape!=(len(flags),):
        raise ValueError('unaligned stage arrays')
    if not np.isfinite(height).all() or streak<1 or lift<=0:
        raise ValueError('invalid event parameters')
    return [t for t in range(streak,len(flags)) if flags[t-streak:t,0].all()
            and not flags[t,0] and np.any(height[:t]>=lift)]


def summarize_trace(actions, flags, height, geometry, *, dt=.05, window=10):
    a,f,h,g=map(np.asarray,(actions,flags,height,geometry))
    if a.ndim!=2 or a.shape[1]!=7 or g.shape!=(len(a),8) or len(f)!=len(a) or len(h)!=len(a):
        raise ValueError('unaligned action/stage/geometry arrays')
    if any(not np.isfinite(v).all() for v in (a,h,g)) or dt<=0 or window<1:
        raise ValueError('nonfinite arrays or invalid timing')
    events=loss_indices(f,h)
    result=dict(steps=len(a),success=bool(f[:,3].any()),events=events,
        event_count=len(events),max_raise_cm=float(h.max()*100),
        lift_sensitivity={str(cm):loss_indices(f,h,lift=cm/100) for cm in (2,4,6)},
        event=None,absence_reason=None)
    if not events:
        result['absence_reason']='no qualifying grasp loss after lift; not evidence of no failure'
        return result
    t=events[0]
    if t<window+1:
        result['absence_reason']='qualifying event lacks full pre-event window'
        return result
    # Stage t is AFTER action t. All pre-event metrics stop at stage/action t-1.
    lo=t-window;pre=g[lo:t];commands=a[lo:t]
    object_velocity=np.diff(g[lo-1:t,:3],axis=0)/dt
    hand_velocity=np.diff(g[lo-1:t,:3]+g[lo-1:t,3:6],axis=0)/dt
    relative_velocity=hand_velocity-object_velocity
    after_open=np.flatnonzero(a[t+1:,6]<-.5)
    regained=np.flatnonzero(f[t+1:,0])
    result['event']=dict(action=t,pre_window=[lo,t-1],post_action_alignment=True,
        on_peg_before=bool(f[:t,1].any()),gripper_at_loss=float(a[t,6]),
        pre_gripper_min=float(commands[:,6].min()),pre_gripper_mean=float(commands[:,6].mean()),
        pre_open_command_count=int(np.sum(commands[:,6]<-.5)),
        next_strong_open_action=int(t+1+after_open[0]) if len(after_open) else None,
        next_grasp_action=int(t+1+regained[0]) if len(regained) else None,
        height_before_cm=float(h[t-1]*100),height_after_cm=float(h[t]*100),
        height_10_actions_after_cm=float(h[min(t+10,len(h)-1)]*100),
        hand_nut_xy_before_cm=float(np.linalg.norm(g[t-1,3:5])*100),
        hand_nut_xy_change_pre_cm=float((np.linalg.norm(pre[-1,3:5])-np.linalg.norm(pre[0,3:5]))*100),
        hand_nut_xy_max_pre_cm=float(np.linalg.norm(pre[:,3:5],axis=1).max()*100),
        nut_peg_xy_before_cm=float(np.linalg.norm(g[t-1,:2])*100),
        nut_tilt_before_deg=float(g[t-1,6]),nut_yaw_before_deg=float(g[t-1,7]),
        object_xy_speed_pre_cm_s=float(np.linalg.norm(object_velocity[:,:2],axis=1).mean()*100),
        hand_xy_speed_pre_cm_s=float(np.linalg.norm(hand_velocity[:,:2],axis=1).mean()*100),
        relative_xy_speed_pre_cm_s=float(np.linalg.norm(relative_velocity[:,:2],axis=1).mean()*100),
        translation_command_pre_mean_norm=float(np.linalg.norm(commands[:,:3],axis=1).mean()),
        translation_command_pre_max_change=float(np.linalg.norm(np.diff(commands[:,:3],axis=0),axis=1).max()),
        rotation_command_pre_mean_norm=float(np.linalg.norm(commands[:,3:6],axis=1).mean()),
        hand_minus_nut_xyz_before_m=g[t-1,3:6].tolist(),nut_minus_peg_xyz_before_m=g[t-1,:3].tolist())
    return result
