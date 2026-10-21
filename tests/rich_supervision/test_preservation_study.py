import pytest
from lewam.rich_supervision.preservation_study import collection_plan,changed_cases,fit_labels,canonical_fit_label


def test_source_plan_excludes_old_and_held_out_and_pairs_without_replacement():
    ids=[f'episode_{i:05}' for i in range(120)]
    split=dict(partitions=dict(train=ids,validation=['v'],test=['t']),episodes=[dict(episode_id=k,length=600) for k in ids])
    phases={k:dict(positive_steps=dict(assembled=[300],tool_hanging=[550],tool_finger_contact=[400])) for k in ids}
    plan=collection_plan(split,phases,'frame_not_inserted');assert plan==collection_plan(split,phases,'frame_not_inserted')
    assert len(plan)==160 and len({r['episode_id'] for r in plan})==40
    assert not {r['episode_id'] for r in plan}&set(ids[:8]+['v','t'])
    for a,b in zip(plan[::2],plan[1::2]):
        assert a['episode_id']==b['episode_id'] and a['flow_seed']==b['flow_seed'] and a['start_step']==b['start_step']==240
        assert not a['perturbed'] and b['perturbed']
    assert all(r['start_step']==490 for r in collection_plan(split,phases,'hanging_incomplete'))


def test_predeclared_eight_fits_cover_all_three_training_seeds_in_both_expanded_arms():
    labels=fit_labels();assert len(labels)==len(set(labels))==8
    assert 'expanded_combined_s0' in labels and 'expanded_recovery_s1' in labels
    with pytest.raises(ValueError):canonical_fit_label('preserve','combined',0)


def test_changed_cases_do_not_count_unchanged_or_pool_episode_identities():
    o={}
    for seed in (70007,170007):
        o[f'frozen_{seed}']=dict(episode_ids=['a','b','c'],episode_successes=[True,False,True])
        o[f'combined_{seed}']=dict(episode_ids=['a','b','c'],episode_successes=[False,True,True])
    rows=changed_cases(o);assert len(rows)==4 and [r['direction'] for r in rows]==['lost','gained','lost','gained']


def test_bounded_pipeline_has_no_duplicate_fit_or_evaluation_and_stays_under_reservation():
    from lewam.rich_supervision.preservation_study import pipeline_stages,reserved_resource_proxy
    rows=pipeline_stages();assert len({r['label'] for r in rows})==len(rows)
    assert sum(r['kind']=='fit' for r in rows)==8 and sum(r['kind']=='evaluation' for r in rows)==16
    assert sum(r['kind']=='collection' for r in rows)==2
    assert [r['seed'] for r in rows if r['kind']=='fit' and r['regime']=='expanded']==[0,0,1,1,7,7]
    assert reserved_resource_proxy()['resource_proxy_usd_not_invoice']<40


def test_expanded_gate_counts_distinct_eligible_demonstrations_and_never_relaxes_twenty():
    from lewam.rich_supervision.preservation_study import expanded_gate
    records=[]
    for i in range(20):
        common=dict(episode_id=f'train{i}',flow_seed=70007,start_step=100,start_state_sha256=f'state{i}',native_success=True,
            finite_actions=True,max_action_absolute=.5,control_success=True,disturbance_eef_displacement_m=.01,
            success_before_correction=False,persistent_success=True)
        records.extend([dict(common,perturbed=False),dict(common,perturbed=True)])
    assert expanded_gate(records)['passed']
    gate=expanded_gate(records[:-2]);assert not gate['passed'] and len(gate['successful_training_demos'])==19
    records[-1]['disturbance_eef_displacement_m']=.004
    assert not expanded_gate(records)['passed']
