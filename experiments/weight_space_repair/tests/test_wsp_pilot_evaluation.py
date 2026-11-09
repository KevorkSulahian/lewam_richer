import json

import pytest

from weight_space_repair.wsp_pilot_evaluation import prepare, execute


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
