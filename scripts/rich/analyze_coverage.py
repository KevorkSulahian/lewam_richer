"""Independently validate duration-study receipts and full numeric/gradient evidence."""
from pathlib import Path
import argparse
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.coverage import RUN_ID,FLOW_SEEDS,episode_seed
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.baseline import episode_successes


def paired(a,b):
    a,b=np.asarray(a,bool),np.asarray(b,bool)
    return {'gained':int((~a&b).sum()),'lost':int((a&~b).sum()),'net':int(b.sum()-a.sum()),
        'gained_indices':np.flatnonzero(~a&b).tolist(),'lost_indices':np.flatnonzero(a&~b).tolist()}


def check_label_joins(arrays,manifest,episodes):
    """Reconcile real saved rows and derive persistence separately by convolution."""
    checks={}
    for partition in ('train','validation'):
        rows=arrays[partition+'_rows'];full_rows=arrays[partition+'_full_rows']
        binary=arrays[partition+'_binary'];full_binary=arrays[partition+'_full_binary']
        assert len(set(rows.tolist()))==len(rows) and len(set(full_rows.tolist()))==len(full_rows)
        lookup={int(row):index for index,row in enumerate(full_rows)}
        indices=[lookup[int(row)] for row in rows]
        assert np.array_equal(binary,full_binary[indices])
        assert np.array_equal(arrays[partition+'_geometry'],arrays[partition+'_full_geometry'][indices])
        positive=np.zeros(5);excluded_by_old_cutoff=np.zeros(5)
        for episode in (e for e in episodes if e['partition']==partition):
            ids=[lookup[row] for row in range(episode['offset'],episode['offset']+episode['length'])]
            flags=full_binary[ids];assert np.isfinite(flags).all()
            eligible=episode['length']-2
            expected=np.zeros(len(flags));success=(flags[:,2]>.5)&(flags[:,3]>.5)
            expected[:-2]=(np.convolve(success.astype(int),np.ones(3,dtype=int),'valid')==3)
            assert np.array_equal(flags[:,4],expected)
            positive+=flags[:eligible].sum(0)
            excluded_by_old_cutoff+=flags[max(0,episode['length']-5):eligible].sum(0)
            selected=rows[arrays[partition+'_episode_ids']==episode['episode_id']]
            assert ((selected>=episode['offset'])&(selected<episode['offset']+eligible)).all()
        assert np.array_equal(positive,manifest['full_positive_counts'][partition])
        assert np.array_equal(binary.sum(0),manifest['positive_counts'][partition])
        checks[partition]={'selected_unique_rows':len(rows),'full_rows':len(full_rows),
            'selected_targets_join_exact':True,'persistence_recomputed_per_episode':True,
            'positive_counts':binary.sum(0).tolist(),'eligible_full_positive_counts':positive.tolist(),
            'eligible_positives_excluded_by_old_last_five_rule':excluded_by_old_cutoff.tolist()}
    train=arrays['train_binary'];ids=arrays['train_episode_ids'];positive=train.sum(0)
    positive_episodes=[len(set(ids[train[:,index]>.5].tolist())) for index in range(5)]
    supported=((positive>=25)&(len(train)-positive>=25)&(np.asarray(positive_episodes)>=5)).tolist()
    assert supported==manifest['binary_loss_mask'] and positive_episodes==manifest['positive_training_episodes']
    assert np.allclose(np.clip((len(train)-positive)/np.maximum(positive,1),.5,20),manifest['pos_weight_train_only'])
    return checks


def main():
    import modal
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--fit-only',action='store_true')
    args=parser.parse_args()
    evidence=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    ev=evidence/'coverage_duration';bulk=ROOT.parent/'artifacts/coverage_duration'/RUN_ID
    volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    def retrieve(remote,destination,expected=None):
        destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists():destination.write_bytes(b''.join(volume.read_file(remote.removeprefix('/vol/lewam'))))
        if expected is not None and file_sha256(destination)!=expected:raise ValueError(f'Persistent bytes differ: {destination}')
        return destination
    for snapshot in ('audit_source','repeatability_source','continue_source'):
        for name,digest in json.loads((evidence/snapshot/'source_manifest.json').read_text()).items():
            assert file_sha256(evidence/snapshot/'source'/name)==digest
    repeat=json.loads((ev/'summary_repeatability.json').read_text());assert repeat['status']=='passed'
    registry=json.loads((ev/'checkpoints.json').read_text());assert set(registry['candidates'])=={'e5','e10','e20'}
    source_config=json.loads(b''.join(volume.read_file('/checkpoints/p_tc_seed42-20261019-v1/lewam_config.json')))
    from lewam.rich_supervision.matched import checkpoint_spec
    config_policies=[checkpoint_spec('frozen')[0],*[entry['policy'] for entry in registry['candidates'].values()]]
    config_checks={}
    for policy in config_policies:
        raw=b''.join(volume.read_file(f'/checkpoints/{policy}/lewam_config.json'))
        assert json.loads(raw)==source_config
        config_checks[policy]={'semantic_identity_to_source':True,'sha256':__import__('hashlib').sha256(raw).hexdigest()}
    manifest=json.loads((ev/'labels/manifest.json').read_text())
    definition=json.loads((ev/'task_definition_check.json').read_text())
    assert definition['source_hashes_match'] and definition['official_source_sha256']==manifest['task_definition_sha256']
    remote_root=f'/results/rich_supervision/modal/{RUN_ID}/coverage_duration'
    new_labels=np.load(retrieve(f'{remote_root}/labels/task_targets.npz',bulk/'task_targets.npz',manifest['label_sha256']))
    retrieve(f'{remote_root}/labels/records.json',ev/'labels/records.json',manifest['records_sha256'])
    retrieve(f'{remote_root}/labels/episodes.json',ev/'labels/episodes.json')
    label_join_checks=check_label_joins(new_labels,manifest,json.loads((ev/'labels/episodes.json').read_text()))
    old_manifest=json.loads((ROOT/'experiments/rich_supervision/evidence/modal/improve-three-20261020-v1/improvements/task_labels_v2/manifest.json').read_text())
    old_labels=np.load(retrieve('/results/rich_supervision/modal/improve-three-20261020-v1/improvements/task_labels_v2/task_targets.npz',
        bulk/'previous_task_targets.npz',old_manifest['label_sha256']))
    shared_label_checks={}
    for partition in ('train','validation'):
        lookup={int(row):i for i,row in enumerate(new_labels[partition+'_full_rows'])}
        indices=[lookup[int(row)] for row in old_labels[partition+'_rows']]
        old_geometry=old_labels[partition+'_geometry'];geometry=new_labels[partition+'_full_geometry'][indices]
        binary=new_labels[partition+'_full_binary'][indices]
        assert np.array_equal(binary,old_labels[partition+'_binary'])
        assert np.allclose(geometry,old_geometry,atol=1e-6,rtol=0)
        shared_label_checks[partition]={'rows':len(indices),'binary_labels_exact':True,
            'geometry_max_absolute_difference':float(np.max(np.abs(geometry-old_geometry)))}
    training=json.loads((ev/'training/training_summary.json').read_text())
    assert training['status']=='passed' and training['short_snapshot_is_exact_training_prefix']
    history=json.loads((ev/'training/task/history.json').read_text());assert [r['epoch'] for r in history]==list(range(1,21))
    assert len({r['validation']['validation_trace_sha256'] for r in history})==1
    executed=json.loads((ev/'training/executed_source_hashes.json').read_text())
    for name,digest in executed.items():assert file_sha256(evidence/'continue_source/source'/name)==digest
    for label,epoch in [('e5',5),('e10',10),('e20',20)]:
        entry=registry['candidates'][label]
        assert entry['epoch']==epoch and entry['policy_updates']==(epoch-1)*256 and entry['head_updates']==epoch*256
        assert entry['strict_native_reload']=='passed' and not entry['forbidden_state_changes']
        assert entry['validation']==history[epoch-1]['validation']
        for name,metadata in entry['checkpoint_manifest'].items():
            digest=__import__('hashlib').sha256();size=0
            for chunk in volume.read_file(f'/checkpoints/{entry["policy"]}/{name}'):
                digest.update(chunk);size+=len(chunk)
            assert digest.hexdigest()==metadata['sha256'] and size==metadata['bytes']
    gradient=retrieve(f'{remote_root}/training/task/all_gradient_updates.jsonl',bulk/'all_gradient_updates.jsonl',training['full_gradient_trace_sha256'])
    updates=[json.loads(line) for line in gradient.read_text().splitlines()]
    assert len(updates)==5120 and [r['updates_completed'] for r in updates]==list(range(5120))
    assert sum(r['trainable_parameters']>0 for r in updates)==4864
    for row in updates:
        assert row['task_metrics']['active_binary_targets']==sum(manifest['binary_loss_mask'])
        assert row['body_lr']==1e-6 and row['head_lr']==1e-3 and row['anchor_weight']==1.
        for group in ('encoder','projector'):
            item=row[group];assert item['weighted_ratio']<=.100001
            expected=row['weight']*item['auxiliary_norm']/item['base_norm'] if item['base_norm'] else 0.
            assert abs(expected-item['weighted_ratio'])<1e-8
    fit_verification={'status':'passed','snapshots':{key:{'epoch':entry['epoch'],
        'policy_updates':entry['policy_updates'],'sha256':entry['sha256']} for key,entry in registry['candidates'].items()},
        'full_gradient_updates_verified':len(updates),'active_policy_updates_verified':4864,
        'source_model_configuration_and_action_normalization_checks':config_checks,
        'shared_old_label_checks':shared_label_checks,'source_hashes_verified':True,
        'label_join_checks':label_join_checks,
        'checkpoint_bytes_read_back_and_verified':True,'test_evaluated':False}
    atomic_json(ev/'fit_verification.json',fit_verification)
    if args.fit_only:
        print(json.dumps(fit_verification));return
    initial=json.loads((ev/'training/task/initial_validation.json').read_text())
    arms=('frozen','e5','e10','e20');outcomes={};traces={};videos={};noise_draws={}
    for arm in arms:
        for seed in FLOW_SEEDS:
            label=f'{arm}_{seed}_r0';folder=ev/'evaluations'/label
            out=json.loads((folder/'outcome.json').read_text());assert out['status']=='passed' and not out['test_evaluated']
            assert len(out['episode_ids'])==30 and len(out['videos'])==30
            paths=list((folder/'native_output').rglob('*_results.txt'));assert len(paths)==1
            assert episode_successes(paths[0].read_text(),expected_count=30)==out['episode_successes']
            if arm!='frozen':assert out['checkpoint_sha256']==registry['candidates'][arm]['sha256']
            local=retrieve(f'{remote_root}/evaluations/{label}/traces.npz',bulk/label/'traces.npz',out['trace_sha256'])
            data=np.load(local);mask=data['execution_masks'];assert mask.shape[1]==30
            assert np.array_equal(data['terminated'].any(0),out['episode_successes'])
            assert np.isfinite(data['actions'][mask]).all()
            outcomes[label]=out;traces[label]={'executed':mask.sum(0).tolist(),'world_steps':len(mask)}
            videos[label]=out['videos']
            draws={};counters=[0]*30
            noise_path=retrieve(f'{remote_root}/evaluations/{label}/noise_trace.json',folder/'noise_trace.json',out['noise_trace_sha256'])
            for row in json.loads(noise_path.read_text()):
                assert len(row['environments'])==len(row['seeds'])==len(row['noise_sha256'])
                for index,seed_value,digest in zip(row['environments'],row['seeds'],row['noise_sha256']):
                    count=counters[index]
                    assert seed_value==episode_seed(out['episode_ids'][index],seed,count)
                    draws[(index,count)]=(seed_value,digest);counters[index]+=1
            noise_draws[label]=draws
    # The duplicate is evidence of repeatability, not an extra baseline sample.
    duplicate=json.loads((ev/'evaluations/frozen_70007_r1/outcome.json').read_text())
    assert duplicate['trace_sha256']==outcomes['frozen_70007_r0']['trace_sha256']
    originals=json.loads((ROOT/'experiments/rich_supervision/evidence/modal/q-prepare-20261019-v4/q_prepare/pilot_validation.json').read_text())
    familiar={r['episode_id'] for r in originals['episodes']}
    ids=outcomes['frozen_70007_r0']['episode_ids'];assert len(familiar)==20 and familiar<=set(ids)
    results={};pairs={};duration={};matched_noise_checks={}
    for seed in FLOW_SEEDS:
        baseline=outcomes[f'frozen_{seed}_r0']
        for arm in arms:
            row=outcomes[f'{arm}_{seed}_r0'];assert row['initial']==baseline['initial']
            assert row['allowlist_sha256']==baseline['allowlist_sha256'] and row['source_sha256']==baseline['source_sha256']
            flags=np.asarray(row['episode_successes']);old=np.asarray([key in familiar for key in ids])
            results[f'{arm}_{seed}']={'successes':int(flags.sum()),'episode_successes':flags.tolist(),
                'previous_20_successes':int(flags[old].sum()),'additional_10_successes':int(flags[~old].sum())}
            pairs[f'{arm}_{seed}']=paired(baseline['episode_successes'],flags)
            base_draws=noise_draws[f'frozen_{seed}_r0'];draws=noise_draws[f'{arm}_{seed}_r0']
            common=set(base_draws)&set(draws);assert len(common)>=30
            assert all(base_draws[key]==draws[key] for key in common)
            matched_noise_checks[f'{arm}_{seed}']={'common_episode_replan_draws_verified':len(common),
                'shared_noise_bytes_exact':True,'total_draws':len(draws)}
        duration[str(seed)]=paired(outcomes[f'e5_{seed}_r0']['episode_successes'],outcomes[f'e20_{seed}_r0']['episode_successes'])
    tests={}
    for name in ('audit_tests','evaluation_tests','fit_tests'):
        suites=ET.parse(ev/f'{name}.xml').getroot().findall('testsuite')
        tests[name]={key:sum(int(s.attrib[key]) for s in suites) for key in ('tests','failures','errors','skipped')}
        assert tests[name]['failures']==tests[name]['errors']==tests[name]['skipped']==0
    costs=[json.loads(path.read_text()) for path in sorted(ev.glob('compute_*.json'))]
    # Preserve the original controller receipt, then reconcile CPU/RAM consistently
    # with the retained 8-CPU/96-GiB proxy: .0000131/core + .00000222/GiB/s.
    controller=json.loads((ev/'compute_controller.json').read_text())
    cpu_rate=.0000131;ram_rate=.00000222
    controller_corrected=controller['seconds']*(cpu_rate+2*ram_rate)
    from datetime import datetime
    calls=json.loads((ev/'controller_calls.json').read_text())
    gate_window=(datetime.fromisoformat(calls[1]['created_at'])-datetime.fromisoformat(calls[0]['created_at'])).total_seconds()
    gate_proxy_upper_bound=gate_window*(2*cpu_rate+4*ram_rate)
    total_proxy=sum(row['estimated_usd'] for row in costs)-controller['estimated_usd']+controller_corrected+gate_proxy_upper_bound
    cost_ledger={'kind':'requested_function_resource_proxy_not_invoice',
        'original_receipts':costs,'controller_original_estimate_usd':controller['estimated_usd'],
        'controller_cpu_ram_reconciled_usd':controller_corrected,
        'cpu_equality_gate_call_window_upper_bound_seconds':gate_window,
        'cpu_equality_gate_proxy_upper_bound_usd':gate_proxy_upper_bound,
        'total_proxy_including_cpu_gate_upper_bound_usd':total_proxy,
        'exclusions':'Build/startup/storage/egress; CPU gate actual billed duration unavailable; call-window upper bound used'}
    atomic_json(ev/'resource_cost_ledger.json',cost_ledger)
    bulk_paths=[ev/'labels/records.json',ev/'labels/episodes.json',*sorted((ev/'evaluations').glob('*/noise_trace.json'))]
    bulk_manifest={'storage':'Modal Volume lewam-rich-supervision-storage','git_policy':'Full streams/caches stay out of the Git tip; concise checksums remain tracked',
        'files':{str(path.relative_to(ev)):{'volume_path':f'{remote_root}/{path.relative_to(ev)}',
            'sha256':file_sha256(path),'bytes':path.stat().st_size} for path in bulk_paths}}
    atomic_json(ev/'bulk_metadata_manifest.json',bulk_manifest)
    comparison={'status':'passed','run_id':RUN_ID,'protocol':'controlled_episode_noise_v1',
        'arms':list(arms),'flow_seeds':list(FLOW_SEEDS),'episode_ids':ids,'results':results,
        'paired_vs_frozen':pairs,'duration_e20_vs_e5':duration,'trace_summaries':traces,
        'matched_noise_checks':matched_noise_checks,
        'repeatability':repeat,'task_labels':manifest,'initial_validation':initial,'history':history,
        'checkpoint_registry':registry,'canonical_tests':tests,'full_gradient_updates_verified':len(updates),
        'shared_old_label_checks':shared_label_checks,
        'label_join_checks':label_join_checks,
        'source_model_configuration_and_action_normalization_checks':config_checks,
        'requested_function_resource_proxy_usd_not_invoice':total_proxy,
        'resource_cost_ledger':cost_ledger,
        'rollouts':270,'unique_starts':30,'training_seeds':[7],'test_evaluated':False,
        'pretraining_overlap':True,'historical_native_discrepancy_resolved':False,
        'repeated_seed_outcomes_not_independent_training_replications':True,
        'analyzer_sha256':file_sha256(Path(__file__))}
    atomic_json(ev/'comparison.json',comparison)
    print(json.dumps({'status':'passed','scores':{key:value['successes'] for key,value in results.items()},
        'duration_e20_vs_e5':duration,'verified_updates':len(updates)}))


if __name__=='__main__':main()
