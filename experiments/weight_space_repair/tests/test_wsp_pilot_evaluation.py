import json

import pytest

from weight_space_repair.wsp_pilot_evaluation import prepare, execute


def test_outer_evaluator_deadline_follows_frozen_native_budget(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from weight_space_repair import wsp_pilot_evaluation
    contract=tmp_path/'contract.json';contract.write_text(json.dumps(dict(maximum_seconds=3600)))
    (tmp_path/'plan.json').write_text(json.dumps(dict(jobs=[dict(profile='X',contract=str(contract),output=str(tmp_path/'native'))],skipped=[])))
    seen=[]
    def fake_run(*args,**kwargs):
        seen.append(kwargs['timeout']);return SimpleNamespace(returncode=0)
    monkeypatch.setattr(wsp_pilot_evaluation.subprocess,'run',fake_run)
    execute(tmp_path)
    assert seen==[3700]


def test_live_outcomes_cannot_be_opened(tmp_path):
    pilot = tmp_path/'live'; pilot.mkdir()
    output = tmp_path/'evaluation'
    with pytest.raises(ValueError, match='not terminal'):
        prepare(pilot, output)
    assert not output.exists()


def test_existing_evaluation_is_never_repeated(tmp_path):
    (tmp_path/'plan.json').write_text(json.dumps(dict(jobs=[])))
    (tmp_path/'execution_intent.json').write_text('{}')
    with pytest.raises(FileExistsError, match='already admitted'):
        execute(tmp_path)


def test_no_submission_skips_without_inference(tmp_path):
    pilot=tmp_path/'pilot'; pilot.mkdir()
    setup=tmp_path/'setup'; setup.mkdir()
    output=tmp_path/'evaluation'
    (pilot/'completion.json').write_text('{}')
    (pilot/'intent.json').write_text(json.dumps(dict(setup_root=str(setup),
        post_submission_pilot_evaluation={})))
    (setup/'profiles_private.json').write_text('{}')
    (setup/'SETUP_CONTRACT.json').write_text('{}')
    assert prepare(pilot,output)==[]
    plan=json.loads((output/'plan.json').read_text())
    assert len(plan['skipped'])==2
    execute(output)
    assert json.loads((output/'completion.json').read_text())['results']==[]


def test_only_bound_validated_patch_can_prepare_fresh_evaluation(tmp_path):
    import torch
    from weight_space_repair.checkpoints import sha256_file
    from weight_space_repair.wsp_store import WeightStore, PatchLimits, patch_identity
    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    pilot=tmp_path/'pilot'; setup=tmp_path/'setup'
    checkpoint=tmp_path/'source.pt'; torch.save({'action_out.1.bias':torch.ones(7)},checkpoint)
    limits=dict(max_changed_parameters=10,max_fraction=1.,max_abs_delta=1.,max_l2_delta=2.)
    store=WeightStore(checkpoint,expected_sha256=sha256_file(checkpoint),editable=['action_out.1.bias'],limits=PatchLimits(**limits))
    value=store.load('action_out.1.bias'); value[0]+=.1; store.save_edit('action_out.1.bias',value)
    patch=tmp_path/'patch'; store.export(patch)
    config=tmp_path/'config.json';config.write_text('{}')
    dataset=tmp_path/'data.h5';dataset.write_bytes(b'synthetic metadata placeholder; no native execution')
    profile=dict(checkpoint=str(checkpoint),checkpoint_sha256=sha256_file(checkpoint),editable=['action_out.1.bias'])
    save(setup/'profiles_private.json',dict(X=profile))
    save(setup/'SETUP_CONTRACT.json',dict(config=str(config),config_sha256=sha256_file(config)))
    save(pilot/'completion.json',dict(status='bounded_pilot_finished'))
    save(pilot/'intent.json',dict(setup_root=str(setup),dataset=str(dataset),dataset_sha256=sha256_file(dataset),
        sessions=[dict(session_id='repair_X',limits=dict(patch_limits=limits,minimum_native_validation_episodes=2))],
        post_submission_pilot_evaluation=dict(exclusions=[],environment_seeds=[10,11],flow_seeds=[12],horizon=400,
            maximum_seconds_per_model=1800,maximum_case_seconds=90)))
    root=pilot/'repair_X'
    save(root/'result.json',dict(status='submitted',patch=str(patch),patch_identity=patch_identity(patch)))
    save(root/'session/completion.json',dict(patch_manifest_sha256=sha256_file(patch/'manifest.json'),
        candidate_sha256=patch_identity(patch),edited_policy_validation_episodes=2))
    with pytest.raises(ValueError, match='validation is not supported'):
        prepare(pilot,tmp_path/'rejected')
    save(root/'forward_requests/turn_0002.json',dict(status='complete',kind='rollout',candidate_sha256=patch_identity(patch),
        request=dict(model='edited',case_ids=['episode_000','episode_001'])))
    output=tmp_path/'evaluation'; jobs=prepare(pilot,output)
    assert len(jobs)==1 and jobs[0]['profile']=='X'
    prepared=json.loads((output/'X_contract.json').read_text())
    assert prepared['environment_seeds']==[10,11]
    assert prepared['source_checkpoint_sha256']==sha256_file(checkpoint)
    assert torch.equal(torch.load(output/'X_submitted.pt',weights_only=True)['action_out.1.bias'],value)
