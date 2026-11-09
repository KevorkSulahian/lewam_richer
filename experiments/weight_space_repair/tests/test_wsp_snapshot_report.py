import numpy as np
import pytest

from weight_space_repair.wsp_snapshot_report import chunk_effect


def test_command_plot_respects_clipping_and_rejects_unmatched_noise():
    base={key:np.zeros((1,),dtype=np.float32) for key in ('z_history','history_pad','action_noise','rgb_history')}
    base['action_chunk']=np.ones((1,10,7),dtype=np.float32)*2
    edited={**base,'action_chunk':base['action_chunk']*.75}
    effect=chunk_effect(base,edited,np.zeros(7),np.ones(7))
    assert effect['max_abs_chunk_delta']==.5
    assert effect['clipped_command_rms_first2']==0 and effect['gripper_sign_flips_first2']==0
    with pytest.raises(ValueError,match='inputs differ'):
        chunk_effect(base,{**edited,'action_noise':np.ones(1,dtype=np.float32)},np.zeros(7),np.ones(7))
