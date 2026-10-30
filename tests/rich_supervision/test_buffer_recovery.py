import importlib.util
import json
from pathlib import Path
import signal
import sys

import pytest
from lewam.rich_supervision.buffer_recovery import EXPECTED, validate_inventory, run_selected
from scripts.rich.research_program import write_new


def test_inventory_rejects_completed_and_unexpected_partial_cases(tmp_path):
    c = dict(new_case_indices=EXPECTED, maximum_new_attempts=104, preserved_files={})
    assert validate_inventory(c, tmp_path)
    d = tmp_path / 'evaluate/history_rich/case_000'; d.mkdir(parents=True)
    with pytest.raises(ValueError, match='Unexpected partial'): validate_inventory(c, tmp_path)
    (d / 'outcome.json').write_text('{}')
    with pytest.raises(ValueError, match='Completed'): validate_inventory(c, tmp_path)
    with pytest.raises(ValueError, match='exactly'): validate_inventory(dict(c, maximum_new_attempts=105), tmp_path)


def test_run_selected_stops_after_failure_and_preserves_partial(tmp_path):
    calls = []
    def evaluate(i, case, target):
        calls.append(i); target.mkdir(); (target / 'partial.txt').write_text('preserve')
        raise RuntimeError('synthetic failure')
    out = tmp_path / 'original_rich'
    with pytest.raises(RuntimeError): run_selected([40,41], list(range(48)), out, evaluate, write_new)
    assert calls == [40] and (out / 'case_040/partial.txt').read_text() == 'preserve'
    assert json.loads((out / 'attempt_040.json').read_text())['prior_attempt'].endswith('case_040')
    with pytest.raises(FileExistsError): run_selected([40,41], list(range(48)), out, evaluate, write_new)
    assert calls == [40]


def test_controller_failure_stops_remaining_arms(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location('recovery_controller', root/'scripts/rich/execute_buffer_recovery.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    c = tmp_path/'contract.json'; c.write_text(json.dumps(dict(authorization='synthetic', arm_order=['original_rich','history_ordinary'],
        evaluation_seconds_per_arm=1, startup_shutdown_grace_seconds=0)))
    scripts=tmp_path/'scripts/rich'; scripts.mkdir(parents=True)
    (scripts/'evaluate_buffer_recovery.py').write_text('import sys\nsys.exit(17)\n')
    monkeypatch.setattr(m,'ROOT',tmp_path); monkeypatch.setattr(m,'OUT',tmp_path/'out')
    monkeypatch.setattr(m,'CONTRACT',c); monkeypatch.setattr(m,'PYTHON',Path(sys.executable)); monkeypatch.setattr(m,'verify',lambda c:None)
    previous={s:signal.getsignal(s) for s in (signal.SIGTERM,signal.SIGINT)}
    try:
        with pytest.raises(RuntimeError,match='exited 17'):m.main()
    finally:
        for s,h in previous.items():signal.signal(s,h)
    assert not (m.OUT/'history_ordinary_started.json').exists()
    assert json.loads((m.OUT/'status.json').read_text())['status']=='stopped_incomplete'
    with pytest.raises(FileExistsError):m.main()
