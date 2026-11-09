import json
import pytest

from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_timing_qualification import require_timing
from weight_space_repair.wsp_live_pilot import run


def test_gate_requires_both_full_sources_and_ignores_task_success(tmp_path):
    path=tmp_path/'completion.json'
    receipt=dict(status='complete',episode_cap_seconds=180,episodes=[
        dict(profile=p,steps=400,all_arrays_exact=True,native_success=False) for p in ('X','Y')])
    path.write_text(json.dumps(receipt))
    assert require_timing(tmp_path,sha256_file(path),180)['status']=='complete'
    receipt['episodes'][1]['steps']=365;path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match='timing qualification'):
        require_timing(tmp_path,sha256_file(path),180)


def test_failed_timing_gate_blocks_live_work_before_runtime_or_output(tmp_path,monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY',raising=False);monkeypatch.delenv('OPENAI_BASE_URL',raising=False)
    root=tmp_path/'timing';root.mkdir();receipt=root/'completion.json';receipt.write_text('{"status":"incomplete"}')
    contract=tmp_path/'contract.json';contract.write_text(json.dumps(dict(status='authorized_frozen',paid_cap_usd=0,
        sessions=[dict(limits=dict(maximum_seconds=2400,maximum_episode_seconds=180))],
        timing_qualification_root=str(root),timing_qualification_sha256=sha256_file(receipt))))
    with pytest.raises(ValueError,match='timing qualification'):
        run(contract,tmp_path/'forbidden')
    assert not (tmp_path/'forbidden').exists()
