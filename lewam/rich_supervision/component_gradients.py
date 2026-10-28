"""Read-only component-gradient arithmetic and fixed TRAIN selection."""
import numpy as np


def parameter_group(name):
    if name.startswith('encoder.projector.'):return 'projector'
    if name.startswith('encoder.'):return 'visual_backbone'
    if name.startswith('blocks.'):return 'transformer_'+name.split('.')[1]
    return 'other_native'


def compare_vectors(a,b):
    a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Aligned finite gradient vectors required')
    aa,bb,ab=float(a@a),float(b@b),float(a@b)
    na,nb=aa**.5,bb**.5
    return dict(left_norm=na,right_norm=nb,cosine=float(np.clip(ab/(na*nb),-1,1)) if na and nb else None,
                right_to_left_norm=nb/na if na else None,dot=ab)


def select_windows(contract):
    """Six shared-success and six progress-only cases, distinct fit episodes."""
    windows=contract['windows'];by_case={}
    for row in windows:
        if row['partition']=='fit':by_case.setdefault(row['case_id'],[]).append(row)
    selected=[];used=set();rng=np.random.default_rng(20261028)
    for joint in [True,False]:
        candidates=[]
        for key,info in sorted(contract['corrections'].items()):
            rows=[r for r in by_case.get(key,[]) if r['step']>=info['takeover_step']]
            if info['joint_success']==joint and len(rows)>=2:candidates.append((key,info,rows))
        order=rng.permutation(len(candidates));count=0
        for i in order:
            key,info,rows=candidates[i]
            if info['episode_id'] in used:continue
            used.add(info['episode_id']);count+=1
            corr=sorted(rows,key=lambda r:r['step']);ordinary=sorted(by_case[info['episode_id']],key=lambda r:r['step'])
            for ci,oi in [(0,3),(-1,8)]:
                selected.append(dict(ordinary=ordinary[oi],corrective=corr[ci],joint_success=joint))
            if count==6:break
        if count!=6:raise ValueError('Insufficient distinct fit sources for declared scope')
    return selected
