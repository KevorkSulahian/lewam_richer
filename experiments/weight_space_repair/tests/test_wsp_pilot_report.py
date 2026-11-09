import json

from weight_space_repair.wsp_pilot_report import build


def test_stopped_trial_is_reported_without_becoming_a_repair(tmp_path):
    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    pilot=tmp_path/'pilot'; setup=tmp_path/'setup'; qualification=tmp_path/'q'
    save(pilot/'completion.json', dict(status='bounded_pilot_finished'))
    save(pilot/'intent.json', dict(setup_root=str(setup),qualification_root=str(qualification),
        model='gpt-6-astra',reasoning_effort='max',sessions=[dict(session_id='repair_X',profile='X',limits={})]))
    save(setup/'profiles_private.json',dict(X=dict(identity='original')))
    save(qualification/'controls/private_qualification_receipts.json',{})
    root=pilot/'repair_X'
    save(root/'result.json',dict(status='stopped_no_retry',error='turn budget exhausted'))
    save(root/'session/turn_0001/intent.json',{})
    save(root/'forward_requests/turn_0002.json',dict(kind='rollout',status='complete',candidate_sha256='abc',
        request=dict(case_ids=['episode_000'],model='edited'),
        result=dict(episode_000=dict(edited=dict(native_success=True,descriptive_failure_category='success')))))
    import numpy as np
    arrays=root/'kernel/work/forward/request_0001';arrays.mkdir(parents=True)
    for model in ('original','edited'):
        np.savez(arrays/f'snapshot_000_{model}_snapshot.npz',action_chunk=np.zeros((1,10,7)))
        np.savez(arrays/f'snapshot_000_{model}_attention.npz',
            b0=np.array([.8,.2]) if model=='original' else np.array([.5,.5]))
    save(root/'forward_requests/turn_0003.json',dict(kind='rollout',status='failed_no_retry',
        request=dict(case_ids=['episode_001','episode_002'],model='original')))
    completed=root/'kernel/work/forward/request_0002/episode_001_original';completed.mkdir(parents=True)
    np.savez(completed/'trace.npz',actions=np.zeros((1,7)))
    from weight_space_repair.checkpoints import sha256_file
    save(completed/'outcome.json',dict(success=True,trace_sha256=sha256_file(completed/'trace.npz')))
    partial=root/'kernel/work/forward/request_0002/episode_002_original';partial.mkdir(parents=True)
    np.savez(partial/'partial_trace.npz',actions=np.zeros((123,7)))
    save(partial/'failure.json',dict(steps=123,error='TimeoutError: rollout wall-time cap reached'))
    report=tmp_path/'report.md'
    summary=build(pilot,report)
    assert summary['rollout_policy_units']==3
    assert summary['failed_dispatched_units']==2
    assert summary['completed_native_episodes']==2
    assert len(summary['partial_episodes'])==1 and summary['partial_episodes'][0]['task_outcome'] is None
    assert summary['practice_trials'][1]['delivered_to_editor'] is False
    assert summary['llm_launches']==1
    assert summary['practice_trials'][0]['success']
    assert 'final_patch_stats' not in summary['sessions'][0]
    assert 'stopped_no_retry' in report.read_text()
    assert (tmp_path/'wsp_live_results/practice.png').exists()
    assert (tmp_path/'wsp_live_results/snapshot_checks.png').exists()
    assert summary['paired_snapshot_checks'][0]['max_abs_chunk_delta']==0
    assert abs(summary['paired_snapshot_checks'][0]['max_abs_attention_delta']-.3)<1e-8
    # Fresh outcomes must remain separate from the successful exposed trial.
    from weight_space_repair.checkpoints import sha256_file
    from weight_space_repair.comparison import summarize
    endpoint=tmp_path/'endpoint'
    outcomes=[dict(initialization=i,flow_seed=42,outcomes=dict(A=i<4,F=i in (0,1,2,4))) for i in range(8)]
    save(endpoint/'records.json',outcomes)
    save(endpoint/'summary.json',dict(comparisons=summarize(outcomes,replicates=100,seed=7)))
    save(endpoint/'completion.json',dict(status='complete',files={
        name:sha256_file(endpoint/name) for name in ('records.json','summary.json')}))
    evaluation=tmp_path/'evaluation'
    save(evaluation/'plan.json',dict(jobs=[dict(profile='X',output=str(endpoint))]))
    save(evaluation/'completion.json',dict(status='finished'))
    report2=tmp_path/'with_endpoint/report.md';report2.parent.mkdir()
    result=build(pilot,report2,evaluation,assets_name='endpoint_results')
    delta=result['evaluation_results']['X']['comparisons']['F_minus_A']
    assert delta['repaired']==delta['regressed']==1 and delta['difference']==0
    assert '4/8 frozen versus 4/8 edited' in report2.read_text()
    assert (report2.parent/'endpoint_results/fresh_endpoint.png').exists()
    assert '(endpoint_results/fresh_endpoint.png)' in report2.read_text()
