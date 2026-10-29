import importlib.util
import json
from pathlib import Path
import signal
import sys
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[2]


def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts/rich'/f'{name}.py')
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


def test_paired_bootstrap_keeps_noise_repeats_together():
    report=module('report_history_pilot')
    left=np.array([[1,0],[0,1]],float);right=1-left
    result=report.grouped_comparison(left,right)
    assert result['difference']==0 and result['interval']==[0,0] and result['episodes']==2
    positive=report.grouped_comparison(np.ones((24,2)),np.zeros((24,2)))
    assert positive['difference']==1 and positive['interval']==[1,1]
    with pytest.raises(ValueError):report.grouped_comparison(np.zeros((24,2)),np.zeros((24,1)))


def test_controller_stops_dependents_after_first_failed_fit(tmp_path,monkeypatch):
    controller=module('execute_history_pilot')
    scripts=tmp_path/'scripts/rich';scripts.mkdir(parents=True)
    (scripts/'run_history_pilot.py').write_text('import sys\nsys.exit(17)\n')
    contract=tmp_path/'contract.json'
    contract.write_text(json.dumps(dict(arms=['original_ordinary','history_ordinary'],
        limits=dict(seconds_per_invocation=1),source_hashes={})))
    monkeypatch.setattr(controller,'ROOT',tmp_path)
    monkeypatch.setattr(controller,'OUT',tmp_path/'output')
    monkeypatch.setattr(controller,'CONTRACT',contract)
    monkeypatch.setattr(controller,'PYTHON',Path(sys.executable))
    previous={s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM)}
    try:
        with pytest.raises(RuntimeError,match='exited 17'):controller.main()
    finally:
        for s,handler in previous.items():signal.signal(s,handler)
    status=json.loads((tmp_path/'output/status.json').read_text())
    assert status['status']=='stopped_incomplete' and not status['completed']
    assert not (tmp_path/'output/fit_history_ordinary_started.json').exists()
    assert not list((tmp_path/'output').glob('evaluate_*'))
    with pytest.raises(FileExistsError):controller.main()
