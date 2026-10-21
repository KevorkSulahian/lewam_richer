"""Training-only relative geometry and reconstructed task-state supervision."""
import numpy as np

REGRESSION_NAMES = ['tip_delta_stand_x','tip_delta_stand_y','tip_delta_stand_z',
    'frame_axis_stand_x','frame_axis_stand_y','frame_axis_stand_z',
    'hole_delta_frame_x','hole_delta_frame_y','hole_delta_frame_z',
    'hole_rotation_col0_x','hole_rotation_col0_y','hole_rotation_col0_z',
    'hole_rotation_col1_x','hole_rotation_col1_y','hole_rotation_col1_z']
BINARY_NAMES = ['frame_finger_contact','tool_finger_contact','assembled','tool_hanging','persistent_task_success']


def relative_geometry(tip,base,stand_rotation,frame_axis,hole,hook,hook_rotation,hole_rotation):
    rs=np.asarray(stand_rotation).reshape(3,3);rf=np.asarray(hook_rotation).reshape(3,3)
    axis=np.asarray(frame_axis);axis=axis/np.linalg.norm(axis)
    rotation=rf.T@np.asarray(hole_rotation).reshape(3,3)
    result=np.concatenate([rs.T@(np.asarray(tip)-base)/.1,rs.T@axis,
        rf.T@(np.asarray(hole)-hook)/.1,rotation[:,0],rotation[:,1]])
    if result.shape!=(15,) or not np.isfinite(result).all():raise ValueError('Invalid task geometry')
    return result.astype(np.float32)


def snapshot(task):
    data=task.sim.data;sites=task.obj_site_id;geom=task.obj_geom_id['stand_base']
    site=lambda name:data.site_xpos[sites[name]]
    tip=site('frame_tip_site' if 'frame_tip_site' in sites else 'frame_mount_site')
    geometry=relative_geometry(tip,data.geom_xpos[geom],data.geom_xmat[geom],
        site('frame_intersection_site')-site('frame_mount_site'),site('tool_hole1_center'),site('frame_hang_site'),
        data.site_xmat[sites['frame_hang_site']],data.site_xmat[sites['tool_hole1_center']])
    binary=[task._check_grasp(task.robots[0].gripper,task.frame.contact_geoms),
        task._check_grasp(task.robots[0].gripper,task.tool.contact_geoms),
        task._check_frame_assembled(),task._check_tool_on_frame()]
    return geometry,np.asarray(binary,dtype=np.float32)


def make_head():
    from torch import nn
    return nn.Sequential(nn.Linear(192,128),nn.SiLU(),nn.Linear(128,20))


def task_loss(prediction,geometry,binary,pos_weight,binary_mask=None):
    import torch
    import torch.nn.functional as F
    mask=torch.ones(5,dtype=torch.bool,device=prediction.device) if binary_mask is None else torch.as_tensor(binary_mask,dtype=torch.bool,device=prediction.device)
    if mask.shape!=(5,) or not bool(mask.any()):raise ValueError('Invalid binary loss mask')
    reg=F.smooth_l1_loss(prediction[:,:15],geometry)
    classification=F.binary_cross_entropy_with_logits(prediction[:,15:][:,mask],binary[:,mask],pos_weight=pos_weight[mask])
    delta=(prediction[:,:15]-geometry).detach().abs()
    metrics={'scaled_geometry_mae':float(delta.mean()),
        'translation_mae_cm':float(delta[:,[0,1,2,6,7,8]].mean())*10,
        'binary_accuracy':float(((prediction[:,15:][:,mask].detach()>0)==(binary[:,mask]>0)).float().mean()),
        'active_binary_targets':int(mask.sum())}
    if bool(mask[-1]):metrics['persistent_brier']=float((prediction[:,-1].detach().sigmoid()-binary[:,-1]).square().mean())
    return reg+classification,metrics
