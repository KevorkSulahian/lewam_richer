import pytest
from lewam.rich_supervision.finetuning import source_statistics,validate_finetuning_run,PROTOCOL,SOURCE_SHA256


def test_pretrained_action_units_preserved_instead_of_refitted_statistics():
    architecture={"action_raw_dim":2,"goal_type":"none"}
    source={**architecture,"action_mean":[.2,-.1],"action_std":[.3,.7]}
    result=source_statistics(source,architecture,"a"*64)
    assert result["action_mean"]==source["action_mean"] and result["action_std"]==source["action_std"]
    assert result["fit_partition"]=="source_pretraining_pool" and not result["refitted_for_finetuning"]
    with pytest.raises(ValueError):source_statistics(source,{**architecture,"goal_type":"last"},"a"*64)
    with pytest.raises(ValueError):source_statistics({**source,"action_std":[0,.7]},architecture,"a"*64)


def test_pretraining_exposure_must_be_disclosed_and_q_test_stays_locked():
    run={"protocol":PROTOCOL,"split_sha256":"b"*64,"fit_partition":"train",
        "initial_checkpoint_sha256":SOURCE_SHA256,"pretraining_evaluation_overlap":True,
        "normalization_source":"unchanged_P_checkpoint"}
    validate_finetuning_run(run,"b"*64,"validation")
    for wrong in [{**run,"pretraining_evaluation_overlap":False},{**run,"initial_checkpoint_sha256":"c"*64}]:
        with pytest.raises(ValueError):validate_finetuning_run(wrong,"b"*64,"validation")
    with pytest.raises(ValueError):validate_finetuning_run(run,"b"*64,"test")
