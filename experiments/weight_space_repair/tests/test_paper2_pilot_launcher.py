import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from weight_space_repair.checkpoints import sha256_file

HERE = Path(__file__).resolve().parents[1] / 'paper2_core_20261113'


def load_launcher():
    spec = importlib.util.spec_from_file_location('run_pilot', HERE / 'run_pilot.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_setup(tmp_path, module, monkeypatch):
    setup_dir = tmp_path / 'setup'
    setup_dir.mkdir()
    (setup_dir / 'SETUP.json').write_text(json.dumps(dict(sessions={n: {} for n in module.ORDER})))
    auth = json.loads((HERE / 'PILOT_AUTHORIZATION.json').read_text())
    auth['setup_sha256'] = sha256_file(setup_dir / 'SETUP.json')
    path = tmp_path / 'auth.json'
    path.write_text(json.dumps(auth))
    monkeypatch.setattr(module, 'AUTHORIZATION', path)
    monkeypatch.setattr(module, 'load_api_key', lambda: None)
    return setup_dir


def test_every_session_runs_once_despite_failures(tmp_path, monkeypatch):
    module = load_launcher()
    setup_dir = fake_setup(tmp_path, module, monkeypatch)
    calls = []

    def run_one(name, spec, setup, root, ledger, auth, **kw):
        calls.append(name)
        root.mkdir(parents=True)
        request = dict(input_token_bound=1000, max_output_tokens=10)
        call = ledger.admit(name, reservation_usd=0.5, final_reserve_usd=0.0, final_only=False, request=request)
        ledger.settle(call, actual_usd=12.0 if name == 'original_E' else 0.1, within_bound=True)
        if name == 'original_F':
            raise RuntimeError('kernel crashed')
        return 'rejected' if name == 'rich_E' else 'valid_unchanged'
    monkeypatch.setattr(module, 'run_one', run_one)
    results = module.main(SimpleNamespace(setup=setup_dir, output=tmp_path / 'out', smoke=False))
    assert calls == module.ORDER
    assert [results[n]['endpoint_class'] for n in module.ORDER] == ['valid_unchanged', 'infrastructure_stopped',
                                                                  'rejected', 'valid_unchanged']
    completion = json.loads((tmp_path / 'out/completion.json').read_text())
    assert completion['not_started'] == []
    assert [w['session'] for w in completion['warnings']] == ['original_E']  # warned, not stopped
    state = json.loads((tmp_path / 'out/ledger/ledger.json').read_text())
    assert state['declared']['unstarted_floor_usd'] == 10.0
    remaining = 50.0 - sum(p['charged_usd'] for p in json.loads((HERE / 'PILOT_AUTHORIZATION.json').read_text()).get('prior_attempts', []))
    assert state['declared']['aggregate_cap_usd'] == round(remaining, 6)
    assert all(s['cap_usd'] == round(remaining, 6) and s['warn_usd'] == 10.0 for s in state['declared']['sessions'].values())


def test_first_call_transport_failure_stops_remaining_sessions(tmp_path, monkeypatch):
    module = load_launcher()
    setup_dir = fake_setup(tmp_path, module, monkeypatch)
    calls = []

    def run_one(name, spec, setup, root, ledger, auth, **kw):
        calls.append(name)
        request = dict(input_token_bound=1000, max_output_tokens=10)
        call = ledger.admit(name, reservation_usd=0.5, final_reserve_usd=0.0, final_only=False, request=request)
        ledger.mark_ambiguous(call)
        return 'infrastructure_stopped'
    monkeypatch.setattr(module, 'run_one', run_one)
    module.main(SimpleNamespace(setup=setup_dir, output=tmp_path / 'out', smoke=False))
    assert calls == ['original_E']
    completion = json.loads((tmp_path / 'out/completion.json').read_text())
    assert completion['not_started'] == module.ORDER[1:]
    assert (tmp_path / 'out/shared_infrastructure_stop.json').exists()


def test_setup_must_match_authorization(tmp_path, monkeypatch):
    module = load_launcher()
    setup_dir = fake_setup(tmp_path, module, monkeypatch)
    (setup_dir / 'SETUP.json').write_text('{"sessions": {}, "changed": true}')
    with pytest.raises(ValueError, match='authorized setup'):
        module.main(SimpleNamespace(setup=setup_dir, output=tmp_path / 'out', smoke=False))
    assert not (tmp_path / 'out').exists()
