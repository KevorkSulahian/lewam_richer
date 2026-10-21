"""SHA-verify and compare two complete native replay traces without GPU work."""
from pathlib import Path
import argparse
import json
import shutil
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.replay import compare_trajectory,compare_numeric,validate_execution_masks


def first_masked_difference(left,right,mask):
    same=(left==right)
    if left.dtype.kind in 'fc': same |= np.isnan(left)&np.isnan(right)
    if same.ndim>2:same=np.all(same,axis=tuple(range(2,same.ndim)))
    locations=np.argwhere((~same)&mask)
    per_env=[]
    for env in range(mask.shape[1]):
        steps=np.flatnonzero((~same[:,env])&mask[:,env]);per_env.append(int(steps[0]) if len(steps) else None)
    return {'first_step_env':locations[0].tolist() if len(locations) else None,'first_step_by_environment':per_env,
        'unequal_step_environment_rows':len(locations)}


def compare_replans(left,right):
    a={r['step']:r for r in left};b={r['step']:r for r in right}
    global_fields=['environments','generator_before','generator_after']
    first={field:None for field in global_fields};missing=[]
    by_env={field:[None]*20 for field in ['latent_history_sha256','history_pad_sha256','proposal_sha256']}
    for step in sorted(set(a)|set(b)):
        if step not in a or step not in b:missing.append(step);continue
        x,y=a[step],b[step]
        for field in global_fields:
            if first[field] is None and x[field]!=y[field]:first[field]=step
        pos_x={env:i for i,env in enumerate(x['environments'])};pos_y={env:i for i,env in enumerate(y['environments'])}
        for env in sorted(set(pos_x)&set(pos_y)):
            for field in by_env:
                if by_env[field][env] is None and x[field][pos_x[env]]!=y[field][pos_y[env]]:by_env[field][env]=step
    return {'first_global_field_difference':first,'steps_present_in_only_one_run':missing,
        'first_difference_by_environment':by_env,'left_replan_calls':len(left),'right_replan_calls':len(right)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',default='full-replay-20261020-v1');args=p.parse_args()
    import modal
    v=modal.Volume.from_name('lewam-rich-supervision-storage')
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/args.run_id/'full_replay'
    bulk=ROOT.parent/'artifacts/full_replay'/args.run_id;bulk.mkdir(parents=True,exist_ok=True)
    outcomes=[];data=[];replans=[]
    for repeat in [0,1]:
        out=json.loads((ev/f'repeat_{repeat}/outcome.json').read_text());outcomes.append(out)
        assert out['status']=='passed' and out['full_trajectory'] and not out['test_evaluated']
        raw=bulk/f'repeat_{repeat}';raw.mkdir(exist_ok=True)
        remote=f'/results/rich_supervision/modal/{args.run_id}/full_replay/repeat_{repeat}'
        for name,expected in [('traces.npz',out['trace_sha256']),('replans.json',out['replans_sha256'])]:
            path=raw/name
            if not path.exists():
                local=ev/f'repeat_{repeat}'/name
                if local.exists():shutil.copyfile(local,path)
                else:path.write_bytes(b''.join(v.read_file(f'{remote}/{name}')))
            assert file_sha256(path)==expected,name
        with np.load(raw/'traces.npz') as archive:data.append({key:archive[key].copy() for key in archive.files})
        replans.append(json.loads((raw/'replans.json').read_text()))
    manifest_path=bulk/'pilot_validation.json'
    if not manifest_path.exists():manifest_path.write_bytes(b''.join(v.read_file('/q/q-prepare-20261019-v4/pilot_validation.json')))
    assert file_sha256(manifest_path)==outcomes[0]['manifest_sha256']
    manifest=json.loads(manifest_path.read_text())
    budgets=[2*r['goal_offset'] for r in manifest['episodes']]
    a,b=data;n=min(len(a['actions']),len(b['actions']));joint=a['execution_masks'][:n]&b['execution_masks'][:n]
    assert len({o['checkpoint_sha256'] for o in outcomes})==1 and len({o['manifest_sha256'] for o in outcomes})==1
    for key in outcomes[0]['source_sha256']:
        assert outcomes[0]['source_sha256'][key]==outcomes[1]['source_sha256'][key],key
    for trace,out in zip(data,outcomes):
        assert len(trace['actions'])==out['world_steps']
        validate_execution_masks(trace['execution_masks'],trace['terminated'],trace['truncated'],
            budgets)
        assert np.array_equal(trace['terminated'].any(axis=0),out['full_result']['episode_successes'])
        assert np.array_equal(trace['states'][1:],trace['post_states'][:-1])
        assert np.array_equal(trace['final_states'],trace['post_states'][-1])
        assert np.isfinite(trace['actions'][trace['execution_masks']]).all()
    numeric={key:compare_trajectory(a[key],b[key],a['execution_masks'],b['execution_masks']) for key in ['actions','states','post_states']}
    channels={key:first_masked_difference(a[key][:n],b[key][:n],joint) for key in ['policy_input_hashes','actions','states','post_states','terminated','truncated']}
    controller={key:first_masked_difference(a[key][:n],b[key][:n],joint) for key in a if key.startswith('controller_')}
    # Aggregate controller differences by env and earliest global timestamp.
    first_controller=[None]*20
    for result in controller.values():
        for env,step in enumerate(result['first_step_by_environment']):
            if step is not None and (first_controller[env] is None or step<first_controller[env]):first_controller[env]=step
    initial={key:compare_numeric(a[key],b[key]) for key in a if key.startswith('initial_')}
    replan=compare_replans(*replans)
    before32={key:compare_numeric(a[key][:32],b[key][:32]) for key in ['actions','states','post_states']}
    # This read-only comparison uses the already completed, fixed prefix reference.
    prefix_path=ROOT.parent/'artifacts/replay_diagnostic/replay-prefix-20261020-v2/native_0/traces.npz'
    prefix_reference=[]
    if prefix_path.exists():
        with np.load(prefix_path) as ref:
            for trace in data:prefix_reference.append({key:compare_numeric(ref[key],trace[key][:32]) for key in ['actions','states']})
    flags=[out['full_result']['episode_successes'] for out in outcomes]
    first_events=[]
    for name,result in channels.items():
        if result['first_step_env'] is not None:first_events.append({'channel':name,'step':result['first_step_env'][0],'environment':result['first_step_env'][1]})
    for name,step in replan['first_global_field_difference'].items():
        if step is not None:first_events.append({'channel':name,'step':step,'environment':None})
    for name,values in replan['first_difference_by_environment'].items():
        for env,step in enumerate(values):
            if step is not None:first_events.append({'channel':name,'step':step,'environment':env})
    for env,step in enumerate(first_controller):
        if step is not None:first_events.append({'channel':'pre_controller','step':step,'environment':env})
    if replan['steps_present_in_only_one_run']:
        first_events.append({'channel':'replan_call_presence','step':replan['steps_present_in_only_one_run'][0],'environment':None})
    first_events.sort(key=lambda e:(e['step'],e['channel'],e['environment'] if e['environment'] is not None else -1))
    historical={}
    evidence=ROOT/'experiments/rich_supervision/evidence/modal'
    for name,relative in [('earlier_16_of_20','ft-from-P-seed7-20261019-v1/fine_tuning/Original'),('staged_reference_13_of_20','staged-dense-seed7-20261020-v1/staged_comparison/frozen')]:
        folder=evidence/relative
        old=json.loads((folder/'evaluation_outcome.json').read_text());videos=json.loads((folder/'video_manifest.json').read_text())
        assert old['checkpoint_sha256']==outcomes[0]['checkpoint_sha256']
        historical[name]={'successes':old['successes'],'episode_successes':old['episode_successes'],
            'flags_match_new_replays':[old['episode_successes']==f for f in flags],
            'byte_identical_native_videos_by_new_replay':[sum(videos[n]['sha256']==m['sha256'] for n,m in o['video_manifest'].items()) for o in outcomes],
            'source_outcome_sha256':file_sha256(folder/'evaluation_outcome.json'),'source_video_manifest_sha256':file_sha256(folder/'video_manifest.json')}
    comparison={'status':'compared','created_at':utc_now(),'run_id':args.run_id,'shared_world_steps':n,
        'world_steps':[len(t['actions']) for t in data],'successes':[sum(f) for f in flags],'episode_successes':flags,
        'outcome_flip_indices':[i for i in range(20) if flags[0][i]!=flags[1][i]],
        'numeric':numeric,'channels':channels,'controller_first_step_by_environment':first_controller,'controller_fields':controller,
        'initial_fields':initial,'replans':replan,'first_events':first_events,'first_32':before32,
        'first_32_against_prior_fixed_prefix':prefix_reference,'checkpoint_sha256':outcomes[0]['checkpoint_sha256'],
        'gpu_identities':[o['hardware']['nvidia_smi'] for o in outcomes],'hardware':[o['hardware'] for o in outcomes],
        'historical_references':historical,'trace_sha256':[o['trace_sha256'] for o in outcomes],'replans_sha256':[o['replans_sha256'] for o in outcomes],
        'full_trace_files_verified':4,'evaluation_manifest_sha256':file_sha256(manifest_path),'episodes':manifest['episodes'],'local_bulk_directory':str(bulk),'test_evaluated':False,'training':False,
        'limits':'Two instrumented full replay runs only; different stop lengths explicit. Exact matches do not establish global determinism; first divergence alone does not prove a causal mechanism.'}
    atomic_json(ev/'comparison.json',comparison)
    print(json.dumps({key:comparison[key] for key in ['status','world_steps','successes','outcome_flip_indices','gpu_identities']},indent=2))
    print(json.dumps({'first_events':first_events[:10]},indent=2))


if __name__=='__main__':main()
