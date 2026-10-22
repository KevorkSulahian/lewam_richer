import numpy as np
import pytest
from lewam.rich_supervision.square import epoch_order, geometry_target, policy_name, primary_protocol


def test_full_pass_orders_cover_every_row_and_are_distinct():
    orders=[epoch_order(137, i) for i in range(120)]
    assert all(np.array_equal(np.sort(x), np.arange(137)) for x in orders)
    assert len({x.tobytes() for x in orders})==120
    assert np.array_equal(orders[17], epoch_order(137,17))


def test_geometry_translation_units_and_rotation_convention():
    target=geometry_target([.1,.2,.3],[0,0,0],[.1,.1,.1],np.eye(3),np.eye(3))
    assert np.allclose(target[:6],[0,1,2,1,2,3])
    assert np.array_equal(target[6:],[1,0,0,0,1,0])
    turn=np.array([[0,-1,0],[1,0,0],[0,0,1]])
    rotated=geometry_target([.1,0,0],[0,0,0],[0,0,0],turn,turn)
    assert np.allclose(rotated[3:6],[0,-1,0])
    assert np.array_equal(rotated[6:],[1,0,0,0,1,0])


def test_bad_geometry_and_undeclared_arms_rejected():
    with pytest.raises(ValueError):geometry_target([np.nan,0,0],[0,0,0],[0,0,0],np.eye(3),np.eye(3))
    with pytest.raises(ValueError):policy_name('toolhang')
    with pytest.raises(ValueError):epoch_order(5,120)


def test_primary_endpoint_and_scope_locked():
    p=primary_protocol()
    assert p['passes']==120 and p['arms']==['vanilla','location']
    assert p['split_counts']==dict(train=120,validation=30,test=50)
    assert 'pass120' in p['selection']
    assert 'Square-only' in p['test_access']
