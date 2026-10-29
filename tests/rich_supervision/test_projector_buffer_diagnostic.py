import importlib.util
import json
from pathlib import Path
import signal
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def controller():
    spec = importlib.util.spec_from_file_location('buffer_controller', ROOT / 'scripts/rich/execute_projector_buffer_diagnostic.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_only_declared_buffers_can_change():
    torch = pytest.importorskip('torch')
    m = controller()
    parent = {k: torch.ones(3) for k in m.KEYS}
    parent['native.weight'] = torch.ones(3)
    parent['native.encoder.projector.net.1.num_batches_tracked'] = torch.tensor(123)
    source = {k.removeprefix('native.'): torch.zeros(3) for k in m.KEYS}
    derived = {k: v.clone() for k, v in parent.items()}
    for k in m.KEYS: derived[k] = source[k.removeprefix('native.')].clone()
    assert m.validate_change(parent, derived, source) == sorted(m.KEYS)
    for key in ('native.weight', 'native.encoder.projector.net.1.num_batches_tracked'):
        bad = dict(derived); bad[key] = bad[key] + 1
        with pytest.raises(ValueError, match='Unpermitted'): m.validate_change(parent, bad, source)
    bad = dict(derived); bad[m.KEYS[0]] = torch.full((3,), float('nan'))
    with pytest.raises(ValueError, match='Invalid'): m.validate_change(parent, bad, source)


@pytest.mark.parametrize('fail_preflight', [True, False])
def test_controller_stops_and_refuses_replay(tmp_path, monkeypatch, fail_preflight):
    m = controller(); contract = tmp_path / 'contract.json'
    contract.write_text(json.dumps(dict(arms=['original_ordinary', 'original_rich'], limits=dict(evaluation_seconds_per_arm=1))))
    monkeypatch.setattr(m, 'ROOT', tmp_path); monkeypatch.setattr(m, 'OUT', tmp_path / 'run')
    monkeypatch.setattr(m, 'CONTRACT', contract); monkeypatch.setattr(m, 'PYTHON', Path(sys.executable))
    monkeypatch.setattr(m, 'verify_sources', lambda c: None)
    def prepare(c, identity):
        if fail_preflight: raise ValueError('failed preflight')
        p = m.OUT / 'derived/original_ordinary/checkpoint.pt'; p.parent.mkdir(parents=True); p.write_bytes(b'fixture')
        return {'original_ordinary': {'derived_sha256': m.file_sha256(p)}}
    monkeypatch.setattr(m, 'prepare', prepare)
    scripts = tmp_path / 'scripts/rich'; scripts.mkdir(parents=True)
    (scripts / 'evaluate_history_pilot.py').write_text('import sys\nsys.exit(17)\n')
    previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        with pytest.raises((ValueError, RuntimeError), match='failed preflight|exited 17'): m.main()
    finally:
        for s, handler in previous.items(): signal.signal(s, handler)
    saved = json.loads((m.OUT / 'status.json').read_text())
    assert saved['status'] == 'stopped_incomplete' and saved['completed'] == []
    assert not (m.OUT / 'original_rich_started.json').exists()
    if fail_preflight: assert not list(m.OUT.glob('*_started.json'))
    with pytest.raises(FileExistsError): m.main()
