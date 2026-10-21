"""Leakage, duplicate grouping and crop alignment are scientific invariants."""
import copy
import numpy as np
import pytest
from lewam.rich_supervision.splits import grouped_split, train_action_statistics, evaluation_manifest, validate_evaluation, content_hash, validate_split,require_test_lock
from lewam.rich_supervision.transforms import frame_crop_bank, transform_box, crop_choice


def inventory(n=12):
    return [{"episode_id": f"episode_{i:05}", "ep_idx": i, "offset": 3*i, "length": 3,
             "initial_state_sha256": f"s{i}", "initial_rgb_sha256": f"r{i}", "trajectory_sha256": f"t{i}"} for i in range(n)]


def test_grouped_duplicates_stay_together_and_manifest_is_immutable():
    episodes = inventory()
    episodes[1]["initial_state_sha256"] = episodes[0]["initial_state_sha256"]
    s = grouped_split(episodes, "fixture", counts={"train":6,"validation":3,"test":3})
    validate_split(s)
    assert next(g for g in s["groups"] if "episode_00000" in g) == ["episode_00000", "episode_00001"]
    assert s == grouped_split(list(reversed(episodes)), "fixture", counts={"train":6,"validation":3,"test":3})
    mutated = copy.deepcopy(s); mutated["partitions"]["test"][0] = mutated["partitions"]["train"][0]
    with pytest.raises(ValueError):validate_split(mutated)


def test_test_outliers_do_not_change_training_statistics():
    s=grouped_split(inventory(),"fixture",counts={"train":6,"validation":3,"test":3})
    a=np.arange(72,dtype=float).reshape(36,2)
    before=train_action_statistics(a,s)
    for e in s["episodes"]:
        if e["episode_id"] not in s["partitions"]["train"]:a[e["offset"]:e["offset"]+3]=1e9
    assert train_action_statistics(a,s)==before
    assert before["row_count"]==18


def test_allowlist_rejects_train_in_pilot_even_when_hash_is_recomputed():
    s=grouped_split(inventory(),"fixture",counts={"train":6,"validation":3,"test":3})
    e=evaluation_manifest(s,"validation",count=2,seed=7)
    e["episodes"][0]["episode_id"]=s["partitions"]["train"][0]
    e["sha256"]=content_hash({k:v for k,v in e.items() if k!="sha256"})
    with pytest.raises(ValueError):validate_evaluation(e,s,"validation")


def test_crop_bank_is_stable_distinct_and_centered_for_validation():
    b=frame_crop_bank("source","episode_00001",13)
    assert len(set(b))==4 and b[0]==(11,11)
    assert b==frame_crop_bank("source","episode_00001",13)
    assert crop_choice(7,1,13,0,training=False)==0
    assert crop_choice(7,1,13,0)==crop_choice(7,1,13,0)


def test_crop_clip_masks_do_not_create_absence_labels():
    r=transform_box([0,0,20,20],11,11)
    assert r["box"]==[0,0,9/202,9/202] and not r["box_valid"]
    assert r["presence"]==1 and r["presence_known"]
    r=transform_box([0,0,5,5],11,11)
    assert not r["box_valid"] and not r["presence_known"] and r["presence"] is None
    with pytest.raises(ValueError):transform_box([4,1,2,10],0,0)


def test_test_access_requires_a_dated_matching_protocol_lock():
    require_test_lock("validation",None,"split")
    for lock in [None,{}, {"status":"locked","split_sha256":"wrong","locked_at":"2026-10-19","protocol_sha256":"a"*64}]:
        with pytest.raises(ValueError):require_test_lock("test",lock,"split")
    require_test_lock("test",{"status":"locked","split_sha256":"split","locked_at":"2026-10-19","protocol_sha256":"a"*64},"split")
