import numpy as np
import pytest
from lewam.rich_supervision.incremental_probes import evaluate_incremental


def fixture():
    rng=np.random.default_rng(18)
    previous=rng.normal(size=(60,2));visual=rng.normal(size=(60,2))
    target=.7*previous+visual
    episodes=np.repeat([f'e{i}' for i in range(12)],5)
    partitions=np.repeat(['fit']*8+['development']*4,5)
    return dict(features={'visual':visual},target=target,previous=previous,
                valid=np.ones_like(target,dtype=bool),episodes=episodes,partitions=partitions)


def test_incremental_signal_and_common_residual_scoring():
    data=fixture(); result=evaluate_incremental(**data)
    ridge=[r for r in result['results'] if r['kind']=='ridge']
    for objective in ['absolute','residual']:
        combined=next(r for r in ridge if r['feature']=='visual' and r['objective']==objective)
        baseline=next(r for r in ridge if r['feature']=='previous_only' and r['objective']==objective)
        assert combined['mse'] < .02*baseline['mse']
        assert combined['matched_previous_minus_combined'] > 0
    fit=data['partitions']=='fit';dev=~fit
    expected=np.mean(((data['previous'][dev]-data['target'][dev])/data['target'][fit].std(0))**2)
    assert result['persistence']['mse']==pytest.approx(expected)
    assert result['audit_rows_scored']==0
    assert result['episodes']==dict(fit=8,development=4)


def test_audit_rows_rejected_and_previous_alignment_required():
    data=fixture();data['partitions'][0]='audit'
    with pytest.raises(ValueError,match='audit'):evaluate_incremental(**data)
    data=fixture();data['previous']=data['previous'][:-1]
    with pytest.raises(ValueError,match='Aligned'):evaluate_incremental(**data)
