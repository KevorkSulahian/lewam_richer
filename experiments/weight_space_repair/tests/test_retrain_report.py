import copy

import pytest

from weight_space_repair.retrain_report import verify_ledger


def test_independent_coverage_audit_rejects_missing_or_repeated_training_rows():
    ledger=[dict(update=1,pass_number=1,ordinary_indices=[0,1],corrective_indices=[0]),
            dict(update=2,pass_number=1,ordinary_indices=[2],corrective_indices=[1])]
    verify_ledger(ledger,dict(ordinary=3,corrective=2),1)
    duplicate=copy.deepcopy(ledger);duplicate[1]['ordinary_indices']=[1,2]
    with pytest.raises(ValueError,match='coverage'):
        verify_ledger(duplicate,dict(ordinary=3,corrective=2),1)
    missing=copy.deepcopy(ledger);missing[1]['corrective_indices']=[]
    with pytest.raises(ValueError,match='coverage'):
        verify_ledger(missing,dict(ordinary=3,corrective=2),1)
    broken=copy.deepcopy(ledger);broken[1]['update']=3
    with pytest.raises(ValueError,match='contiguous'):
        verify_ledger(broken,dict(ordinary=3,corrective=2),1)
