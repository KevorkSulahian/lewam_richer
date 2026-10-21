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
