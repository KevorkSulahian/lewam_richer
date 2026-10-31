import json
import numpy as np
import pytest
from lewam.rich_supervision.paired_corrections import PairRecorder,takeover_reason


def args():
    return dict(image=np.zeros((2,2,3),np.uint8),state=np.zeros(2),student=np.zeros(7),
                teacher=np.ones(7),owner='teacher',reason='stagnation_heuristic',
                memory_before={'phase':'carry'},memory_after={'phase':'lower'},
                observation_id='ep:0',student_observation_id='ep:0',teacher_observation_id='ep:0',noise_seed=7)


def test_pair_alignment_and_transaction(tmp_path):
    r=PairRecorder(tmp_path/'pairs',episode_id='ep',fit_episodes=['ep'],source_sha256='a'*64)
    bad=args();bad['teacher_observation_id']='ep:1'
    with pytest.raises(ValueError,match='same observation'):r.begin(**bad)
    applied=r.begin(**args())
    with pytest.raises(ValueError,match='Unacknowledged'):r.begin(**args())
    with pytest.raises(ValueError,match='differs'):r.acknowledge(applied=np.zeros(7),post_state=np.zeros(2),success=False)
    row=r.acknowledge(applied=applied,post_state=np.ones(2),success=True)
    assert not row['observed_student_failure'] and not row['student_executed']
    assert row['preference_label']=='teacher_designated'
    assert len(list((tmp_path/'pairs').glob('*executed.json')))==1


def test_partition_and_reuse_guard(tmp_path):
    with pytest.raises(ValueError,match='Fit'):PairRecorder(tmp_path/'x',episode_id='audit',fit_episodes=['ep'],source_sha256='x')
    PairRecorder(tmp_path/'x',episode_id='ep',fit_episodes=['ep'],source_sha256='x')
    with pytest.raises(FileExistsError):PairRecorder(tmp_path/'x',episode_id='ep',fit_episodes=['ep'],source_sha256='x')


def test_takeover_is_not_fixed_time_or_success():
    history=[dict(success=False,grasp=False,distance=1-i*.01) for i in range(40)]
    assert takeover_reason(history) is None
    history=[dict(success=False,grasp=False,distance=1.) for i in range(40)]
    assert takeover_reason(history)=='stagnation_heuristic'
    history[-1]['success']=True
    assert takeover_reason(history) is None


def test_preference_gradient_direction_and_reference_detach():
    torch=pytest.importorskip('torch')
    from lewam.rich_supervision.paired_flow_objective import paired_preference_loss
    good=torch.tensor([1.,2.],requires_grad=True);other=torch.tensor([1.,2.],requires_grad=True)
    ref=torch.tensor([1.,2.],requires_grad=True)
    loss=paired_preference_loss(good,other,ref,ref,torch.tensor([True,False]));loss.backward()
    assert good.grad[0]>0 and other.grad[0]<0
    assert good.grad[1]==0 and other.grad[1]==0 and ref.grad is None


def test_first_action_loss_masks_unobserved_teacher_future():
    torch=pytest.importorskip('torch')
    from types import SimpleNamespace
    from lewam.rich_supervision.paired_flow_objective import first_action_flow_errors
    class Native:
        action_raw_dim=2;num_actions_pred=3;n_clean_actions=1;n_state_tokens=1;z_dim=2
        action_head='flow';goal_type='none'
        def forward_mot(self,h,p,c,a,s,t,ts):
            self.noisy=a
            return torch.zeros_like(a),None
    native=Native();commands=torch.tensor([[2.,3.]])
    noise=torch.ones(1,3,2);times=torch.tensor([.5])
    result=first_action_flow_errors(SimpleNamespace(native=native),torch.zeros(1,2,2),torch.zeros(1,2,dtype=torch.bool),commands,noise,times)
    torch.testing.assert_close(result,torch.tensor([2.5]))
    torch.testing.assert_close(native.noisy[:,1:],torch.full((1,2,2),.5))
