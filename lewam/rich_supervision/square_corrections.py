"""Bounded Square correction study and a training-only pose-feedback controller."""
from pathlib import Path
import numpy as np
RUN_ID='square-corrections-20261023-v1'
SOURCE_RUN='square-from-scratch-20261022-v1'
SOURCE_SHA='9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae'
CONFIG_SHA='44d2fba95193d31b43d0cf2e43d147e4f7346ae4968a4cee0056e2c7e77a854b'
SEEDS=(70007,170007)
FIT_SEED=7
PASSES=20
ANCHOR_BATCH=48
EXTRA_BATCH=16
TAKEOVER_STEP=120
HORIZON=400

def output_root(storage):return Path(storage)/'results/rich_supervision/modal'/RUN_ID
def source_root(storage):return Path(storage)/'checkpoints'/f'square_vanilla_{SOURCE_RUN}'
def checkpoint_root(storage,arm):
    if arm not in ('control','corrective'):raise ValueError('Unknown arm')
    return Path(storage)/'checkpoints'/f'square_{arm}_{RUN_ID}'

def pose(p,r):
    t=np.eye(4);t[:3,3]=p;t[:3,:3]=np.asarray(r).reshape(3,3);return t

def pose_error(target,current):
    from scipy.spatial.transform import Rotation
    return float(np.linalg.norm(target[:3,3]-current[:3,3])),float(Rotation.from_matrix(target[:3,:3]@current[:3,:3].T).magnitude())

def pose_action(ctrl,target,current,grip):
    from scipy.spatial.transform import Rotation
    scale=(np.asarray(ctrl.output_max)-np.asarray(ctrl.output_min))/2
    assert np.allclose(ctrl.input_min,-1) and np.allclose(ctrl.input_max,1) and np.all(scale>0)
    origin=np.eye(3) if ctrl.input_ref_frame=='world' else np.asarray(ctrl.origin_ori)
    assert origin.shape==(3,3) and ctrl.input_ref_frame in ('world','base')
    value=np.zeros(7)
    value[:3]=origin.T@(target[:3,3]-current[:3,3])/scale[:3]
    rotation=(origin.T@target[:3,:3])@(origin.T@current[:3,:3]).T
    value[3:6]=Rotation.from_matrix(rotation).as_rotvec()/scale[3:6];value[6]=grip
    return np.clip(value,-1,1).astype(np.float32)

def task_parts(task):
    robot=task.robots[0];arm=robot.arms[0]
    ctrl=next(c for c in robot.composite_controller.part_controllers.values() if getattr(c,'input_type',None)=='delta' and c.control_dim==6)
    nut=task.nuts[task.nut_id];assert task.nut_id==0 and nut.name=='SquareNut'
    return ctrl,robot.eef_site_id[arm],task.obj_body_id[nut.name],task.peg1_body_id,nut

def scene(task):
    ctrl,site,nut_id,peg_id,nut=task_parts(task);d=task.sim.data
    return dict(ctrl=ctrl,eef=pose(d.site_xpos[site],d.site_xmat[site]),nut=pose(d.body_xpos[nut_id],d.body_xmat[nut_id]),
        peg=pose(d.body_xpos[peg_id],d.body_xmat[peg_id]),grasp=bool(task._check_grasp(task.robots[0].gripper,nut.contact_geoms)),success=bool(task._check_success()))

class Corrector:
    """Object-relative source approach, verified pickup, peg-relative carry/release.

    Source references are from this TRAIN demonstration. All current object/hand
    poses are privileged collection inputs, never learned-policy inputs.
    """
    def __init__(self,reference):
        self.ref=reference;self.retries=0;self.reset()

    def reset(self):
        self.phase='open_raise';self.index=0;self.waypoint_ticks=0;self.ticks=0;self.grasp_streak=0;self.target=None;self.missing=0;self.open_ticks=0

    def transition(self,phase):self.phase=phase;self.ticks=0;self.target=None

    def action(self,task):
        s=scene(task);self.ticks+=1
        self.grasp_streak=self.grasp_streak+1 if s['grasp'] else 0
        eef,nut,peg=s['eef'],s['nut'],s['peg'];grip=-1.
        if self.phase=='open_raise':
            if self.target is None:
                self.target=eef.copy();self.target[2,3]=max(eef[2,3],task.table_offset[2]+.27)
            target=self.target
            if self.ticks>=10 and pose_error(target,eef)[0]<.012:
                self.index=max(0,int(self.ref['close_index'])-8);self.transition('pregrasp')
        elif self.phase=='pregrasp':
            i=int(self.ref['close_index'])
            target=nut@np.linalg.inv(self.ref['nut'][i])@self.ref['eef'][i];target[2,3]+=.08
            error=pose_error(target,eef)
            if error[0]<.012 and error[1]<.12:self.transition('approach')
        elif self.phase=='approach':
            i=min(self.index,int(self.ref['grasp_index']))
            target=nut@np.linalg.inv(self.ref['nut'][i])@self.ref['eef'][i]
            grip=1. if i>=int(self.ref['close_index']) else -1.
            error=pose_error(target,eef)
            if i<int(self.ref['grasp_index']) and error[0]<.006 and error[1]<.08:self.index+=1
            if i>=int(self.ref['close_index']) and self.grasp_streak>=3:
                self.pickup_height=nut[2,3];self.transition('secure_lift')
        elif self.phase=='secure_lift':
            if self.target is None:self.target=eef.copy();self.target[2,3]+=.14
            target=self.target;grip=1.
            if s['grasp'] and nut[2,3]-self.pickup_height>=.10:
                self.index=int(self.ref['lift_index']);self.transition('carry')
        elif self.phase in ('carry','lower'):
            # A square opening has four equivalent level orientations. Choose
            # the source demonstration's reachable quarter-turn above the peg,
            # instead of replaying contact tilt. Ring symmetry does not imply
            # equal arm reachability for every attached gripper orientation.
            from scipy.spatial.transform import Rotation
            if not hasattr(self,'placement_rotation') or self.phase=='carry' and self.ticks==1:
                candidates=[peg[:3,:3]@Rotation.from_euler('z',k*np.pi/2).as_matrix() for k in range(4)]
                source_orientation=self.ref['nut'][int(self.ref['release_index']),:3,:3]
                self.placement_rotation=min(candidates,key=lambda r:Rotation.from_matrix(r@source_orientation.T).magnitude())
            clearance=.12 if self.phase=='carry' else .065
            desired_nut=pose(peg[:3,3]+peg[:3,:3]@np.array([0.,0.,clearance]),self.placement_rotation)
            target=desired_nut@np.linalg.inv(nut)@eef;grip=1.
            error=pose_error(desired_nut,nut)
            if self.phase=='carry' and error[0]<.01 and error[1]<.12:self.transition('lower')
            elif self.phase=='lower':
                horizontal=np.linalg.norm((peg[:3,:3].T@(nut[:3,3]-peg[:3,3]))[:2])
                # Fingers can support the ring above its final resting height.
                # Release after centered, level descent; actual completion gates
                # all data, never proximity alone.
                if horizontal<.012 and error[1]<.15 and (error[0]<.012 or self.ticks>=28):self.transition('release')
        elif self.phase=='release':
            if self.target is None:self.target=eef.copy()
            target=self.target;grip=-1.;self.open_ticks+=1
            if self.ticks>=12:self.transition('retreat')
        else:
            if self.target is None:self.target=eef.copy();self.target[2,3]+=.12
            target=self.target;grip=-1.;self.open_ticks+=1
        if self.phase in ('secure_lift','carry'):
            self.missing=0 if s['grasp'] else self.missing+1
            if self.missing>=8:
                self.retries+=1;self.reset();self.retries=min(self.retries,3)
        if self.phase in ('open_raise','pregrasp','approach','secure_lift') and self.ticks>110:
            self.retries+=1;self.reset();self.retries=min(self.retries,3)
        error=pose_error(target,eef)
        return pose_action(s['ctrl'],target,eef,grip),dict(target_position_error_m=error[0],target_rotation_error_rad=error[1],phase=self.phase,reference_index=int(self.index),grasp=s['grasp'],open_ticks=self.open_ticks,retries=self.retries)

def qualification_gate(records):
    keys=[(r['episode_id'],r['kind']) for r in records]
    if len(keys)!=len(set(keys)) or any(k not in ('control','miss') for _,k in keys):raise ValueError('Duplicate or unknown qualification attempts')
    controls={r['episode_id']:r for r in records if r['kind']=='control'}
    disturbed=[r for r in records if r['kind']=='miss']
    if len(controls)!=16 or len(disturbed)!=16:raise ValueError('Incomplete fixed qualification population')
    if {r['episode_id'] for r in disturbed}!=set(controls):raise ValueError('Unmatched qualification sources')
    pairs=[r for r in disturbed if r['qualified_success'] and controls[r['episode_id']]['qualified_success'] and r['miss_displacement_m']>=.005]
    return dict(passed=sum(r['qualified_success'] for r in controls.values())>=14 and sum(r['qualified_success'] for r in disturbed)>=12 and len(pairs)>=12,
        control_successes=sum(r['qualified_success'] for r in controls.values()),miss_successes=sum(r['qualified_success'] for r in disturbed),
        paired_distinct_demos=len(pairs),requirements=dict(controls=14,misses=12,paired_distinct=12))

def corrective_starts(heights,takeover,actions):
    """Only expert action starts, with complete native five-frame future state."""
    if takeover is None or not 2<=takeover<len(heights):raise ValueError('Missing expert takeover or history')
    lifted=np.flatnonzero((np.arange(len(heights))>=takeover)&(np.asarray(heights)>=.04))
    if not len(lifted):return np.empty(0,np.int64)
    last=min(int(lifted[0])+10,actions-5)
    rows=np.arange(takeover,last+1,dtype=np.int64)
    return rows[np.unique(np.linspace(0,len(rows)-1,min(256,len(rows)),dtype=int))] if len(rows) else rows

def select_corrections(records,controls,train_ids):
    allowed=set(train_ids);clean={r['episode_id']:r for r in controls}
    if len(clean)!=len(controls):raise ValueError('Duplicate clean controls')
    keys=[(r['episode_id'],r['flow_seed']) for r in records]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate natural attempts')
    if any(r['episode_id'] not in allowed for r in [*records,*controls]):raise ValueError('Correction source outside TRAIN')
    selected=[r for r in records if r['qualified_success'] and r['eligible_failed_pickup'] and clean[r['episode_id']]['qualified_success']]
    selected=sorted(selected,key=lambda r:(r['episode_id'],r['flow_seed']))[:24]
    return selected,dict(passed=len(selected)>=12 and len({r['episode_id'] for r in selected})>=8,
        traces=len(selected),distinct_demos=len({r['episode_id'] for r in selected}),minimum_traces=12,minimum_distinct_demos=8)


def controller_digest(source=None):
    """Pin executable controller semantics independently of unrelated curation helpers."""
    import ast,hashlib
    source=Path(__file__).read_text() if source is None else source
    names={'pose','pose_error','pose_action','task_parts','scene','Corrector'}
    tree=ast.parse(source);nodes=[n for n in tree.body if getattr(n,'name',None) in names]
    assert len(nodes)==len(names)
    return hashlib.sha256(ast.dump(ast.Module(body=nodes,type_ignores=[]),include_attributes=False).encode()).hexdigest()

def fit_schedule(anchor_count,extra_count,epoch):
    from .transforms import stable_seed
    if min(anchor_count,extra_count)<1 or not 0<=epoch<PASSES:raise ValueError('Invalid complete-pass schedule')
    steps=(anchor_count+ANCHOR_BATCH-1)//ANCHOR_BATCH
    order=np.random.default_rng(stable_seed(FIT_SEED,epoch,'square-correction-anchor')).permutation(anchor_count)
    pool=np.random.default_rng(stable_seed(FIT_SEED,'square-correction-extra')).permutation(extra_count)
    stream=(epoch*steps*EXTRA_BATCH+np.arange(steps*EXTRA_BATCH))%extra_count
    return order,pool[stream]

def verify_rollout_trace(trace,record):
    """Use the recorder's shape/dtype-aware digest, not a raw-byte digest."""
    from .replay import array_sha256
    actions=np.asarray(trace['actions'])
    if len(actions)!=record['steps'] or bool(trace['success'].any())!=record['success']:raise ValueError('Trace outcome mismatch')
    if not np.isfinite(actions).all() or np.max(np.abs(actions))>1.000001:raise ValueError('Invalid executed actions')
    if array_sha256(trace['states'][0])!=record['initial']['state']:raise ValueError('Initial state identity mismatch')
