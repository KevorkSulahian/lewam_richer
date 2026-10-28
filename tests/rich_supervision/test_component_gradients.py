import json
from pathlib import Path
import numpy as np
import pytest
from lewam.rich_supervision.component_gradients import compare_vectors,select_windows,parameter_group


def test_cosine_zero_unused_and_norm_ratios():
    r=compare_vectors([1.,2.],[-2.,-4.]);assert r['cosine']==pytest.approx(-1);assert r['right_to_left_norm']==2
    assert compare_vectors([0.,0.],[1.,0.])['cosine'] is None
    assert compare_vectors([1.,0.],[0.,0.])['right_to_left_norm']==0
    with pytest.raises(ValueError):compare_vectors([np.nan],[1.])
    assert parameter_group('encoder.projector.net.0.weight')=='projector'
    assert parameter_group('blocks.3.out_state.weight')=='transformer_3'


def test_fixed_selection_excludes_audit_prefixes_and_duplicate_episodes():
    root=Path(__file__).resolve().parents[2]
    path=root.parent/'artifacts/research_v2/information_cache_contract_v1.json'
    if not path.exists():pytest.skip('Local immutable input contract unavailable')
    contract=json.loads(path.read_text());rows=select_windows(contract)
    assert rows==select_windows(contract) and len(rows)==24
    assert len({r['corrective']['episode_id'] for r in rows})==12
    assert sum(r['joint_success'] for r in rows)==12
    for pair in rows:
        a,b=pair['ordinary'],pair['corrective']
        assert a['partition']==b['partition']=='fit'
        assert a['episode_id']==b['episode_id']
        assert b['step']>=b['takeover_step']
