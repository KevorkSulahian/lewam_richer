import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / 'paper2_core_20261113'


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_selected_cases_inclusive_and_default():
    ev = load('eval_panel')
    cases = [dict(index=i) for i in range(300)]
    assert ev.selected_cases(cases, {}) == cases
    got = ev.selected_cases(cases, dict(indices=[100, 299]))
    assert [c['index'] for c in got] == list(range(100, 300))
    assert ev.completion_name(dict(name='s1', indices=[0, 99])) == 'completion_s1.json'
    assert ev.completion_name(dict(name='full')) == 'completion.json'


def test_stage_contracts_partition_full_contract():
    st = load('build_stage_contract')
    full = HERE / 'PANEL_K_EVAL_CONTRACT.json'
    labels = [e['label'] for e in json.loads(full.read_text())['endpoints']]
    s1, s2, s3 = (st.build(full, k) for k in (1, 2, 3))
    assert s1['indices'] == [0, 99] and s2['indices'] == [100, 299] and s3['indices'] == [0, 299]
    assert [e['label'] for e in s1['endpoints']] == [e['label'] for e in s2['endpoints']]
    assert sorted([e['label'] for e in s1['endpoints']] + [e['label'] for e in s3['endpoints']]) == sorted(labels)
    assert s1['status'] == 'frozen_before_panel_outcomes'


def test_analysis_restricted_to_stage(tmp_path):
    an = load('analyze_panel')
    contract = dict(name='s1', indices=[0, 1], endpoints=[dict(label='A_x', arm='A', source='x'),
                                                          dict(label='E_x', arm='E', source='x')])
    rows = [dict(endpoint='A_x', index=i, success=s) for i, s in [(0, False), (1, True), (2, True)]]
    rows += [dict(endpoint='E_x', index=0, success=True), dict(endpoint='E_x', index=1, success=True),
             dict(endpoint='Z', index=0, success=True)]
    (tmp_path / 'rows.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    (tmp_path / 'c.json').write_text(json.dumps(contract))
    an.main(tmp_path / 'c.json', tmp_path, tmp_path / 'o.json')
    out = json.loads((tmp_path / 'o.json').read_text())
    assert out['endpoints']['A_x']['n'] == 2 and out['complete'] is False
    assert out['endpoints']['E_x']['vs_A'] == dict(n=2, repairs=1, regressions=0, diff=0.5, mcnemar_p=1.0)
