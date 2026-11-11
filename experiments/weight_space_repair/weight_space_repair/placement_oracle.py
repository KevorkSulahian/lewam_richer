"""Past-only placement-stall trigger and privileged bounded pose teacher.

Thresholds are exploratory engineering choices, not reference-paper gates.
No retries, regrasp search or post-outcome parameter tuning.
"""
import numpy as np
from lewam.rich_supervision.square_corrections import scene, pose, pose_action, pose_error


def sample(task, initial_z):
 s=scene(task);nut=s['nut'];peg=s['peg']
 return dict(grasp=s['grasp'],on_peg=bool(task.on_peg(nut[:3,3],task.nut_id)),
             height=float(nut[2,3]-initial_z),peg_xy=float(np.linalg.norm((nut[:3,3]-peg[:3,3])[:2])))


def ready(samples):
 if len(samples)<20:return False
 window=samples[-20:]
 return (all(s['grasp'] and not s['on_peg'] for s in window)
         and window[-1]['height']>=.04 and max(s['peg_xy'] for s in window)<=.03
         and abs(window[0]['peg_xy']-window[-1]['peg_xy'])<=.005)


class PlacementOracle:
 def __init__(self,task,*,release_only=False):
  from scipy.spatial.transform import Rotation
  s=scene(task);self.release_only=release_only;self.ticks=0;self.phase='release' if release_only else 'align_lower';self.phase_ticks=0
  self.target=None
  rotations=[s['peg'][:3,:3]@Rotation.from_euler('z',k*np.pi/2).as_matrix() for k in range(4)]
  self.rotation=min(rotations,key=lambda r:Rotation.from_matrix(r@s['nut'][:3,:3].T).magnitude())

 def action(self,task):
  s=scene(task);eef,nut,peg=s['eef'],s['nut'],s['peg'];self.ticks+=1;self.phase_ticks+=1
  phase=self.phase
  if phase=='align_lower':
   desired=pose(peg[:3,3]+peg[:3,:3]@np.array([0.,0.,.065]),self.rotation)
   target=desired@np.linalg.inv(nut)@eef;grip=1.
   distance,angle=pose_error(desired,nut)
   horizontal=np.linalg.norm((peg[:3,:3].T@(nut[:3,3]-peg[:3,3]))[:2])
   if horizontal<.012 and angle<.15 and (distance<.012 or self.phase_ticks>=28):
    self.phase='release';self.phase_ticks=0;self.target=None
  elif phase=='release':
   if self.target is None:self.target=eef.copy()
   target=self.target;grip=-1.
   if self.phase_ticks>=12:self.phase='retreat';self.phase_ticks=0;self.target=None
  else:
   if self.target is None:self.target=eef.copy();self.target[2,3]+=.12
   target=self.target;grip=-1.
  return pose_action(s['ctrl'],target,eef,grip),dict(phase=phase,ticks=self.ticks)
