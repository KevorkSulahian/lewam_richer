"""Offline comparison of the fresh frozen trace with the retained 16/20 replay."""
from pathlib import Path
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.replay import compare_numeric,compare_trajectory
from lewam.rich_supervision.improvements import RUN_ID


def main():
    import modal
    evidence=ROOT/'experiments/rich_supervision/evidence/modal'
    base_out=json.loads((evidence/'full-replay-20261020-v1/full_replay/repeat_0/outcome.json').read_text())
    folder=evidence/RUN_ID/'improvements';fresh_out=json.loads((folder/'evaluations/frozen/outcome.json').read_text())
    assert base_out['checkpoint_sha256']==fresh_out['checkpoint_sha256']
    base=ROOT.parent/'artifacts/full_replay/full-replay-20261020-v1/repeat_0/traces.npz'
    fresh=ROOT.parent/'artifacts/three_improvements'/RUN_ID/'frozen/traces.npz'
    volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    for path,remote,expected in [(base,'/results/rich_supervision/modal/full-replay-20261020-v1/full_replay/repeat_0/traces.npz',base_out['trace_sha256']),
        (fresh,f'/results/rich_supervision/modal/{RUN_ID}/improvements/evaluations/frozen/traces.npz',fresh_out['trace_sha256'])]:
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():path.write_bytes(b''.join(volume.read_file(remote)))
        assert file_sha256(path)==expected
    with np.load(base) as aa,np.load(fresh) as bb:
        a={k:aa[k] for k in aa.files};b={k:bb[k] for k in bb.files}
    initial={k:compare_numeric(a[k],b[k]) for k in a if k.startswith('initial_')}
    summary={'reference_trace_sha256':file_sha256(base),'fresh_trace_sha256':file_sha256(fresh),
        'initial_fields':len(initial),'initial_mismatches':{k:v for k,v in initial.items() if not v['equal']},
        'reference_successes':sum(base_out['full_result']['episode_successes']),'fresh_successes':sum(fresh_out['full_result']['episode_successes'])}
    for key in ['actions','post_states']:
        row=compare_trajectory(a[key],b[key],a['execution_masks'],b['execution_masks'])
        row['executed'].pop('per_step_max_absolute_finite_difference');summary[key]=row
    length=min(len(a['post_states']),len(b['post_states']))
    delta=np.abs(a['post_states'][:length]-b['post_states'][:length]);summary['post_state_max_difference_per_step']=delta.max((1,2)).tolist()
    summary['identical_action_prefix_steps']=summary['actions']['executed']['first_unequal_step_env_feature'][0] if not summary['actions']['executed']['equal'] else length
    summary['post_state_max_difference_step_0']=float(delta[0].max());summary['step_0_state_differing_starts']=np.flatnonzero(delta[0].max(1)>0).tolist()
    input_differences=np.argwhere(a['policy_input_hashes'][:length]!=b['policy_input_hashes'][:length])
    summary['first_policy_input_difference_step_env']=input_differences[0].tolist() if len(input_differences) else None
    old=evidence/'staged-dense-seed7-20261020-v1/staged_comparison/frozen'
    historical=json.loads((old/'evaluation_outcome.json').read_text());videos=json.loads((old/'video_manifest.json').read_text())
    summary['historical_13_flags_equal']=historical['episode_successes']==fresh_out['full_result']['episode_successes']
    summary['historical_13_identical_native_videos']=sum(videos[name]['sha256']==r['sha256'] for name,r in fresh_out['video_manifest'].items())
    summary['recorded_backend_settings_equal']=all(base_out['hardware'][k]==fresh_out['hardware'][k] for k in base_out['hardware'] if k!='nvidia_smi')
    summary['interpretation']='Recorded initial fields match; post-step differences precede first action differences. Numerical rollout variation is observed; cause is not established. CPU model is unknown in these receipts.'
    summary['producer_sha256']=file_sha256(Path(__file__))
    atomic_json(folder/'frozen_historical_variation.json',summary)
    print(json.dumps({k:summary[k] for k in ['reference_successes','fresh_successes','initial_fields','initial_mismatches','identical_action_prefix_steps','post_state_max_difference_step_0','historical_13_flags_equal','historical_13_identical_native_videos']},indent=2))


if __name__=='__main__':main()
