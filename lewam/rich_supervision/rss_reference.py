"""Command-aware reference extraction; ignore contact before the hand closes."""
import numpy as np


class InvalidReference(AssertionError):
    """A source lacks the ordered stages required by the fixed corrector."""


def reference_indices(actions, grasp, height):
    actions=np.asarray(actions);grasp=np.asarray(grasp,dtype=bool);height=np.asarray(height)
    if actions.ndim!=2 or actions.shape[1]!=7 or len(actions)!=len(grasp) or height.shape!=(len(actions),) or len(actions)<3:
        raise InvalidReference('Inconsistent recorded reference dimensions')
    if not np.isfinite(actions).all() or not np.isfinite(height).all():
        raise InvalidReference('Nonfinite recorded reference')
    closing=np.flatnonzero(actions[:,6]>0)
    if not len(closing):raise InvalidReference('Source lacks a closing command')
    close=int(closing[0])
    sustained=np.flatnonzero(np.convolve(grasp.astype(int),np.ones(3,dtype=int),mode='valid')==3)+2
    # The old helper indexed an empty closing-command prefix when incidental
    # contact preceded closure. Preserve its result whenever that prefix exists.
    valid=sustained[sustained>=close]
    if not len(valid):raise InvalidReference('Source lacks sustained native grasp after a closing command')
    gi=int(valid[0]);lifted=np.flatnonzero((height-height[0]>=.06)&(np.arange(len(height))>gi))
    if not len(lifted):raise InvalidReference('Source lacks six-centimeter lift')
    li=int(lifted[0]);opened=np.flatnonzero((actions[:,6]<0)&(np.arange(len(actions))>li))
    if not len(opened):raise InvalidReference('Source lacks release')
    return dict(close_index=close,grasp_index=gi,lift_index=li,release_index=int(opened[0]-1))


def reference(runtime,group):
    from scripts.rich.qualify_square_corrections import restore_reference
    from .square_corrections import scene
    xml=group.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
    states=group['states'][:];actions=group['actions'][:];runtime.reset(xml,states[0]);task=runtime.env.env
    values=[]
    for state in states:
        restore_reference(task,state);values.append(scene(task))
    nut=np.asarray([s['nut'] for s in values])
    indices=reference_indices(actions,[s['grasp'] for s in values],nut[:,2,3])
    return dict(eef=np.asarray([s['eef'] for s in values]),nut=nut,
        peg=np.asarray([s['peg'] for s in values]),**indices),xml,states[0]
