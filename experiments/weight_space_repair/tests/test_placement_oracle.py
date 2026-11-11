import numpy as np
from weight_space_repair.placement_oracle import ready

def test_stall_trigger_is_past_only_and_rejects_transit_release_and_motion():
 s=[dict(grasp=True,on_peg=False,height=.05,peg_xy=.02) for _ in range(20)]
 assert ready(s) and not ready(s[:-1])
 s[0]['peg_xy']=.029
 assert not ready(s)
 s[0]['peg_xy']=.02;s[-1]['on_peg']=True
 assert not ready(s)
 s[-1]['on_peg']=False;s[-3]['grasp']=False
 assert not ready(s)

def test_pose_teacher_phase_order_and_bound(monkeypatch):
 import weight_space_repair.placement_oracle as m
 # Synthetic geometry fixture; the test establishes phase semantics, not robot success.
 nut=np.eye(4);nut[2,3]=.065;peg=np.eye(4);eef=np.eye(4)
 scene=dict(nut=nut,peg=peg,eef=eef,ctrl=object(),grasp=True,success=False)
 monkeypatch.setattr(m,'scene',lambda task:scene)
 monkeypatch.setattr(m,'pose_action',lambda ctrl,target,current,grip:np.r_[target[:3,3],np.zeros(3),grip])
 oracle=m.PlacementOracle(None)
 a,log=oracle.action(None);assert a[-1]==1 and log['phase']=='align_lower'
 for _ in range(12):a,log=oracle.action(None);assert a[-1]==-1 and log['phase']=='release'
 a,log=oracle.action(None);assert log['phase']=='retreat' and a[2]==.12
 release=m.PlacementOracle(None,release_only=True);a,log=release.action(None)
 assert log['phase']=='release' and a[-1]==-1
