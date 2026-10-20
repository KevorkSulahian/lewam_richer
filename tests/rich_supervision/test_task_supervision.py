import numpy as np
from lewam.rich_supervision.task_supervision import relative_geometry


def test_relative_targets_are_invariant_to_global_rotation_and_translation():
    tip=np.array([.1,.2,.3]);base=np.zeros(3);axis=np.array([0.,0.,1.]);hole=tip+.1;hook=tip-.1
    original=relative_geometry(tip,base,np.eye(3),axis,hole,hook,np.eye(3),np.eye(3))
    rotation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    translation=np.array([3.,2.,1.])
    changed=relative_geometry(rotation@tip+translation,rotation@base+translation,rotation,
        rotation@axis,rotation@hole+translation,rotation@hook+translation,rotation,rotation)
    np.testing.assert_allclose(original,changed,atol=1e-6)
    np.testing.assert_allclose(original[:3],[1,2,3])
