import copy

import numpy as np
import pytest
import torch

from weight_space_repair.llm_ready import encode_history, counterbalanced_prompts
from weight_space_repair.proposals import EditBudget
from weight_space_repair.rich_comparison import paired_counts, validate, RICH_SHA, ORIGINAL_SHA


def test_paired_counts_require_identical_starts_and_flow():
    case=dict(state_sha256="s", xml_sha256="x", rgb_sha256="r", environment_seed=1, flow_seed=2, horizon=400)
    a=[dict(index=i, success=i<2, case=case) for i in range(4)]
    b=[dict(index=i, success=i in (0, 2), case=case) for i in range(4)]
    assert paired_counts(a,b)==dict(both_success=1, original_only_success=1, rich_only_success=1,both_failure=1)
    bad=copy.deepcopy(b);bad[0]["case"]["flow_seed"]=3
    with pytest.raises(ValueError, match="state/noise"):
        paired_counts(a,bad)
    with pytest.raises(ValueError, match="identities"):
        paired_counts(a,b[:-1])


def test_missing_primary_rich_checkpoint_stops_before_run(tmp_path):
    path=str(tmp_path/'missing.pt')
    c=dict(partition="discovery",paid_cap_usd=0,retries=0,checkpoint=path,
        hashes={path:RICH_SHA},original_checkpoint_sha256=ORIGINAL_SHA,
        maximum_seconds=1200,maximum_case_seconds=90)
    with pytest.raises(FileNotFoundError,match="do not substitute"):
        validate(c)
    c["hashes"][path]=ORIGINAL_SHA
    with pytest.raises(ValueError,match="identity"):
        validate(c)


def test_shared_rgb_is_encoded_by_each_models_own_encoder():
    class Encoder(torch.nn.Module):
        def __init__(self,scale):
            super().__init__();self.scale=torch.nn.Parameter(torch.tensor(float(scale)))
        def encode(self,x):
            return x.mean((1,2,3))[:,None]*self.scale
    rgb=np.ones((4,224,224,3),np.uint8)*200
    cfg=dict(history_len=2,history_stride=1,z_dim=1)
    first,pad=encode_history(Encoder(1),rgb,2,cfg)
    second,pad2=encode_history(Encoder(2),rgb,2,cfg)
    assert torch.equal(pad,pad2) and torch.allclose(second,first*2) and not pad.any()
    _,initial=encode_history(Encoder(1),rgb,0,cfg)
    assert initial.tolist()==[[True,False]]


def test_llm_prompts_counterbalance_labels_and_exclude_confirmation():
    def model(slot,marker):
        return dict(shapes={"action_out.1.bias":[7]},self_trajectory_slot=slot,
            compact_weights={},observations=[marker],diagnostics={"ablation":marker})
    evidence=dict(partition="discovery",architecture={},limitations=[],models={
        "original":model(0,"evidence_alpha"),"rich":model(1,"evidence_beta")})
    prompts=counterbalanced_prompts(evidence,EditBudget())
    assert len(prompts)==8
    assert 'evidence_alpha' in prompts['order_1_X_plain']
    assert 'evidence_alpha' in prompts['order_2_Y_plain']
    assert 'ablation' not in prompts['order_1_X_plain']
    assert 'ablation' in prompts['order_1_X_diagnostic']
    assert 'fine-tuned' not in prompts['order_1_X_plain']
    evidence['partition']='confirmation'
    with pytest.raises(ValueError,match="discovery"):
        counterbalanced_prompts(evidence,EditBudget())
