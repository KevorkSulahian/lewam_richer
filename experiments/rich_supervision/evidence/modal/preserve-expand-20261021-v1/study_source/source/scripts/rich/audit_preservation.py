"""Offline native-phase audit of every gained/lost case, with paired divergence."""
from pathlib import Path
import argparse
import inspect
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.preservation_study import RUN_ID,LOCATION_RUN,RECOVERY_RUN,changed_cases,collection_plan
from lewam.rich_supervision.recovery import PHASE_NAMES,FAILURE_NAMES,failure_category,restore_native_contact_state
from lewam.rich_supervision.replay import seeded_base_initializer,array_sha256
from lewam.rich_supervision.provenance import atomic_json,file_sha256


def main():
    import torch
    torch.set_num_threads(8);torch.set_num_interop_threads(4)
    from robosuite.environments.base import MujocoEnv
    from lewam.envs.robomimic_gc_env import RoboMimicGCEnv
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',action='store_true');args=p.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=args.resume);locations={}
    for seed in (70007,170007):
        for arm in ('frozen','combined'):
            run,stage=(RECOVERY_RUN,'self_recovery_fit') if arm=='frozen' else (LOCATION_RUN,'recovery_location')
            locations[f'{arm}_{seed}']=args.storage/'results/rich_supervision/modal'/run/stage/'evaluations'/f'{arm}_{seed}'
    outcomes={k:json.loads((v/'outcome.json').read_text()) for k,v in locations.items()};cases=changed_cases(outcomes)
    assert len(cases)==19 and sum(r['direction']=='lost' for r in cases)==11
    box=[0];MujocoEnv.__init__=seeded_base_initializer(MujocoEnv.__init__,lambda:box[0],71000)
    env=RoboMimicGCEnv(str(ROOT/'assets/robomimic_toolhang_env_meta.json'));records=[]
    if args.resume:
        receipt=json.loads((out.parent/'audit_interruption.json').read_text())
        assert file_sha256(out.parent/'audit_partial_records.json')==receipt['partial_records_sha256']
        records=json.loads((out.parent/'audit_partial_records.json').read_text())
        assert len(records)==receipt['completed_cases']
        assert all(any(all(r[k]==c[k] for k in ('seed','index','episode_id','direction')) for c in cases) for r in records)
    for seed in (70007,170007):
        paths={arm:locations[f'{arm}_{seed}'] for arm in ('frozen','combined')}
        archives={arm:np.load(path/'traces.npz') for arm,path in paths.items()}
        post={arm:trace['post_states'] for arm,trace in archives.items()}
        for arm,path in paths.items():assert file_sha256(path/'traces.npz')==outcomes[f'{arm}_{seed}']['trace_sha256']
        for case in [r for r in cases if r['seed']==seed and (r['seed'],r['index']) not in {(x['seed'],x['index']) for x in records}]:
            i=case['index'];pair={};trajectories={}
            for arm,trace in archives.items():
                env.set_state(trace[f'initial_{i}_state']);task=env.env.env
                assert file_sha256(Path(inspect.getsourcefile(type(task))))==outcomes[f'{arm}_{seed}']['source_sha256']['task_definition']
                assert array_sha256(np.asarray(env.render()))==array_sha256(trace[f'initial_{i}_rgb'])
                steps=np.flatnonzero(trace['execution_masks'][:,i]);flags=[];eef=[]
                for step in steps:
                    restore_native_contact_state(task,post[arm][step,i])
                    flags.append([task._check_grasp(task.robots[0].gripper,task.frame.contact_geoms),task._check_grasp(task.robots[0].gripper,task.tool.contact_geoms),task._check_frame_assembled(),task._check_tool_on_frame()])
                    eef.append(task.sim.data.site_xpos[env._eef_site].copy())
                flags=np.asarray(flags,bool);native=outcomes[f'{arm}_{seed}']['episode_successes'][i]
                assert bool(flags[-1,2] and flags[-1,3])==native
                pair[arm]=dict(category=failure_category(flags,native),steps=len(steps),native_success=native,
                    ever=dict(zip(PHASE_NAMES,map(bool,flags.any(0)))),final=dict(zip(PHASE_NAMES,map(bool,flags[-1]))),
                    first={name:int(np.flatnonzero(flags[:,j])[0]) if flags[:,j].any() else None for j,name in enumerate(PHASE_NAMES)},
                    trace_sha256=outcomes[f'{arm}_{seed}']['trace_sha256'],video_dir=outcomes[f'{arm}_{seed}']['video_dir'],
                    native_video=outcomes[f'{arm}_{seed}']['videos'][f'env_{i}.mp4'])
                trajectories[arm]=np.asarray(eef)
            count=min(len(v) for v in trajectories.values());distance=np.linalg.norm(trajectories['frozen'][:count]-trajectories['combined'][:count],axis=1)
            a,b=archives['frozen']['actions'][:count,i],archives['combined']['actions'][:count,i]
            rms=np.sqrt(np.mean((a-b)**2,axis=1));active=rms>.05
            sustained=np.convolve(active.astype(int),np.ones(5,dtype=int),mode='valid')==5 if count>=5 else np.zeros(0,bool)
            row=dict(**case,pair=pair,common_steps=count,first_eef_separation_over_1cm=int(np.flatnonzero(distance>.01)[0]) if (distance>.01).any() else None,
                first_five_step_raw_action_rms_over_005=int(np.flatnonzero(sustained)[0]) if sustained.any() else None,
                maximum_eef_separation_m=float(distance.max()),maximum_raw_action_rms=float(rms.max()))
            records.append(row);atomic_json(out/'records.json',records);print(json.dumps({**case,'categories':{a:v['category'] for a,v in pair.items()}}),flush=True)
        for archive in archives.values():archive.close()
    env.close();counts={k:sum(r['direction']=='lost' and r['pair']['combined']['category']==k for r in records) for k in FAILURE_NAMES}
    target=max(FAILURE_NAMES,key=lambda key:counts[key])
    split=json.loads((args.storage/'q/q-prepare-20261019-v4/split.json').read_text())
    phases_path=args.storage/'results/rich_supervision/modal/coverage-duration-20261020-v1/coverage_duration/labels/episodes.json'
    phases={r['episode_id']:r for r in json.loads(phases_path.read_text()) if r['partition']=='train'}
    plan=collection_plan(split,phases,target);atomic_json(out/'collection_plan.json',plan)
    atomic_json(out/'summary.json',dict(status='passed',run_id=RUN_ID,changed_cases=len(records),lost=11,gained=8,lost_stage_counts=counts,
        target_category=target,new_source_demos=40,new_attempts=160,collection_plan_sha256=file_sha256(out/'collection_plan.json'),
        records_sha256=file_sha256(out/'records.json'),train_phase_source_sha256=file_sha256(phases_path),source_sha256=file_sha256(Path(__file__)),
        new_rollouts=0,test_evaluated=False,causal_attribution=False))


if __name__=='__main__':main()
