import copy
import pytest
from weight_space_repair.research_partitions import registry,validate_registry,require_collection_partition,helper_gate


def test_no_partition_overlap_or_exposure():
    r=registry();assert len(r)==304
    with pytest.raises(ValueError):validate_registry(r,[r[0]['environment_seed']])
    r[-1]['environment_seed']=r[0]['environment_seed']
    with pytest.raises(ValueError):validate_registry(r)


def test_only_collection_is_fitting_eligible():
    for name in ['H','D','V','T','FIT',None]:
        with pytest.raises(ValueError):require_collection_partition({'partition':name})
    require_collection_partition({'partition':'C'})


def test_gate_stops_partial_regressions_and_noop_preservation():
    rows=[dict(index=i,outcomes={a:dict(success=i>=2,trigger=100) for a in ['baseline','candidate','release']}) for i in range(64)]
    for r in rows[:2]:r['outcomes']['candidate']['success']=True
    assert helper_gate(rows)['collection_enabled']
    with pytest.raises(ValueError):helper_gate(rows[:-1])
    r=copy.deepcopy(rows);r[3]['outcomes']['candidate']['success']=False
    assert helper_gate(r)['status']=='negative_preservation'
    r=copy.deepcopy(rows)
    for x in r[2:]:x['outcomes']['candidate']['trigger']=None
    assert helper_gate(r)['status']=='insufficient_coverage'
