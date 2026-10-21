"""Independently validate all fixed-study numeric traces and paired outcomes."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.improvements import RUN_ID,BLENDS,FITS
from lewam.rich_supervision.matched import CHECKPOINTS,checkpoint_spec,paired_counts
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.replay import validate_execution_masks,compare_numeric,array_sha256
from lewam.rich_supervision.baseline import episode_successes


def main():
    import modal
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--phase',choices=['blends','all'],default='all')
    args=parser.parse_args();arms=['frozen','staged',*BLENDS]+(list(FITS) if args.phase=='all' else [])
    volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    exp=ROOT/'experiments/rich_supervision';ev=exp/'evidence/modal'/RUN_ID/'improvements'
    remote=f'/results/rich_supervision/modal/{RUN_ID}/improvements';bulk=ROOT.parent/'artifacts/three_improvements'/RUN_ID
    bulk.mkdir(parents=True,exist_ok=True)
    def retrieve(path,local,expected=None):
        local.parent.mkdir(parents=True,exist_ok=True)
        if not local.exists():local.write_bytes(b''.join(volume.read_file(path)))
        if expected and file_sha256(local)!=expected:raise ValueError(f'Artifact differs: {local}')
        return local
    manifest_path=retrieve('/q/q-prepare-20261019-v4/pilot_validation.json',bulk/'pilot_validation.json')
    manifest=json.loads(manifest_path.read_text());budgets=[2*r['goal_offset'] for r in manifest['episodes']]
    registry=json.loads((ev/'checkpoints.json').read_text())
    results={};stages={};configs={};executed={};provenance={};checks={};world_steps={};reference_initial=None
    for arm in arms:
        folder=ev/'evaluations'/arm;outcome=json.loads((folder/'outcome.json').read_text())
        expected=CHECKPOINTS[arm] if arm in CHECKPOINTS else registry['candidates'][arm]['sha256']
        assert outcome['status']=='passed' and outcome['full_trajectory'] and outcome['variant']=='native'
        assert outcome['source_sha256']['sidecar']==file_sha256(ev.parent/'blends/source/scripts/rich/diagnose_replay.py')
        assert outcome['checkpoint_sha256']==expected and outcome['manifest_sha256']==file_sha256(manifest_path)
        assert outcome['flow_seed']==70007 and outcome['process_seed'] is None and not outcome['test_evaluated']
        flags=episode_successes((folder/'native_results.txt').read_text(),expected_count=20)
        assert flags==outcome['full_result']['episode_successes']
        assert np.isclose(sum(flags)*5,outcome['full_result']['success_rate'])
        policy=checkpoint_spec(arm)[0] if arm in CHECKPOINTS else registry['candidates'][arm]['policy']
        config_path=retrieve(f'/checkpoints/{policy}/lewam_config.json',bulk/f'config_{arm}.json')
        configs[arm]=json.loads(config_path.read_text())
        trace_path=retrieve(f'{remote}/evaluations/{arm}/traces.npz',bulk/arm/'traces.npz',outcome['trace_sha256'])
        retrieve(f'{remote}/evaluations/{arm}/replans.json',bulk/arm/'replans.json',outcome['replans_sha256'])
        with np.load(trace_path) as archive:
            masks=archive['execution_masks'];terminated=archive['terminated'];truncated=archive['truncated']
            validate_execution_masks(masks,terminated,truncated,budgets)
            assert np.array_equal(terminated.any(axis=0),flags)
            assert np.array_equal(archive['states'][1:],archive['post_states'][:-1])
            assert np.array_equal(archive['final_states'],archive['post_states'][-1])
            assert len(archive['actions'])==outcome['world_steps'] and np.isfinite(archive['actions'][masks]).all()
            initial={name:archive[name].copy() for name in archive.files if name.startswith('initial_')}
        if arm=='frozen':reference_initial=initial
        else:
            equality={name:compare_numeric(reference_initial[name],initial[name]) for name in reference_initial}
            assert all(row['equal'] for row in equality.values()),f'Initial simulator state/image mismatch: {arm}'
            assert configs[arm]==configs['frozen']
            source={key:results['frozen']['source_sha256'][key]==outcome['source_sha256'][key]
                for key in results['frozen']['source_sha256'] if key!='sidecar'}
            assert all(source.values()) and results['frozen']['runtime']==outcome['runtime']
            settings=['torch_threads','torch_interop_threads','cudnn_version','matmul_precision','cuda_matmul_tf32','cudnn_tf32','thread_environment']
            assert all(results['frozen']['hardware'][k]==outcome['hardware'][k] for k in settings)
            checks[arm]={'initial_numeric_fields_equal':len(equality),'protected_runtime_sources_equal':source,
                'runtime_and_backend_equal':True,'model_config_equal':True}
        assert outcome['hardware']['torch_threads']==8 and outcome['hardware']['torch_interop_threads']==4
        assert outcome['native_budget']==max(budgets)
        stage=json.loads((ev/'stages'/arm/'summary.json').read_text())
        assert stage['status']=='passed' and stage['trace_sha256']==outcome['trace_sha256']
        assert [r['native_success'] for r in stage['records']]==flags
        phase_path=retrieve(f'{remote}/stages/{arm}/phases.npz',bulk/f'phases_{arm}.npz',stage['phase_sha256'])
        with np.load(phase_path) as archive:
            assert np.array_equal(archive['execution_masks'],masks)
            phases=archive['phases']
        assert phases.shape==(*masks.shape,4) and phases.dtype==bool
        for i,row in enumerate(stage['records']):
            values=phases[masks[:,i],i]
            assert row['index']==i and row['executed']==len(values)
            assert row['ever']==dict(zip(stage['phase_names'],map(bool,values.any(axis=0))))
            assert row['final']==dict(zip(stage['phase_names'],map(bool,values[-1])))
        results[arm]=outcome;stages[arm]=stage;executed[arm]=masks.sum(axis=0).tolist();world_steps[arm]=len(masks)
        provenance[arm]={'outcome_sha256':file_sha256(folder/'outcome.json'),'checkpoint_sha256':expected,
            'trace_sha256':outcome['trace_sha256'],'replans_sha256':outcome['replans_sha256'],
            'remote_trace_directory':f'{remote}/evaluations/{arm}','model_config_sha256':file_sha256(config_path),
            'stage_summary_sha256':file_sha256(ev/'stages'/arm/'summary.json'),'phase_sha256':stage['phase_sha256']}
    assert len({stages[a]['task_definition_sha256'] for a in arms})==1
    flags={a:results[a]['full_result']['episode_successes'] for a in arms}
    categories=['success','never_assembled','assembly_lost','hanging_incomplete']
    summary={'status':'passed','created_at':utc_now(),'run_id':RUN_ID,'phase':args.phase,'arms':arms,
        'successes':{a:sum(flags[a]) for a in arms},'episode_successes':flags,
        'paired_vs_frozen':{a:paired_counts(flags['frozen'],flags[a]) for a in arms if a!='frozen'},
        'failure_categories':{a:{c:sum(r['failure_category']==c for r in stages[a]['records']) for c in categories} for a in arms},
        'stages':stages,'initial_and_runtime_checks':checks,'provenance':provenance,'executed':executed,'world_steps':world_steps,
        'hardware':{a:results[a]['hardware'] for a in arms},'episodes':manifest['episodes'],'manifest_sha256':file_sha256(manifest_path),
        'new_rollouts':20*len(arms),'unique_starts':20,'pretraining_evaluation_overlap':True,'test_evaluated':False,
        'limits':'Single fit seed; repeatedly used familiar starts. Exploratory validation comparison, no significance/generalization claim. Historical variation unresolved; no score retries.'}
    variation_path=ev/'frozen_historical_variation.json'
    if variation_path.exists():
        variation=json.loads(variation_path.read_text())
        assert variation['fresh_trace_sha256']==provenance['frozen']['trace_sha256']
        summary['frozen_historical_variation']=variation
        historical=json.loads((exp/'evidence/modal/full-replay-20261020-v1/full_replay/repeat_0/outcome.json').read_text())
        historical_flags=historical['full_result']['episode_successes']
        summary['secondary_paired_vs_retained_16_frozen']={a:paired_counts(historical_flags,flags[a]) for a in arms}
        summary['secondary_context_rule']='Post-hoc sensitivity context only; does not replace the fixed fresh reference or add rollouts.'
    if args.phase=='all':
        training=json.loads((ev/'training/training_summary.json').read_text())
        assert training['status']=='passed' and training['matched_warm_initialization_and_traces'] and training['teacher_state_unchanged']
        assert training['source_checkpoint_unchanged'] and not training['test_evaluated']
        assert training['task_label_relative_directory']=='task_labels_v2'
        label=json.loads((ev/'task_labels_v2/manifest.json').read_text())
        assert label['status']=='passed' and not label['test_labels_generated']
        assert label['binary_loss_mask']==[True,True,True,True,False] and not label['target_values_changed']
        retrieve(f'{remote}/task_labels_v2/task_targets.npz',bulk/'task_targets.npz',label['label_sha256'])
        with np.load(bulk/'task_targets.npz') as arrays:
            for partition in ['train','validation']:
                assert array_sha256(arrays[partition+'_rows'])==label['row_array_sha256'][partition]
                assert len(np.unique(arrays[partition+'_rows']))==label['record_counts'][partition]
                assert arrays[partition+'_geometry'].shape==(label['record_counts'][partition],15)
                assert arrays[partition+'_binary'].shape==(label['record_counts'][partition],5)
                assert np.array_equal(arrays[partition+'_binary'].sum(0),label['positive_counts'][partition])
        for row in training['outcomes']:
            assert row['policy_updates']==1024 and row['head_updates']==1280 and row['cap_enforced_updates']==1024
            assert not row['forbidden_parameter_or_buffer_changes'] and row['strict_native_reload']=='passed'
            assert all(v<=.100001 for v in row['maximum_capped_ratios'].values())
            assert registry['candidates'][row['arm']]['sha256']==row['final_policy_file_sha256']
            assert row['final_policy_file_sha256']==provenance[row['arm']]['checkpoint_sha256']
        summary['training']=training;summary['task_labels']={k:v for k,v in label.items() if k!='records'}
    atomic_json(ev/f'comparison_{args.phase}.json',summary)
    print(json.dumps({k:summary[k] for k in ['status','successes','paired_vs_frozen','new_rollouts']},indent=2))


if __name__=='__main__':main()
