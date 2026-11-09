import numpy as np
import torch

from lewam.models.lewam import MoTBlock
from weight_space_repair.wsp_feedback import capture_edit_activations,FeedbackBackend
from weight_space_repair.wsp_native import NativeBackend


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__();self.blocks=torch.nn.ModuleList([MoTBlock(8,2,False,False)]);self.n_flow_steps=2
    def forward(self):
        value=torch.ones(1,4,8);mask=torch.zeros(1,1,4,4)
        for _ in range(self.n_flow_steps):
            value=self.blocks[0](value,mask,(2,slice(0,0),slice(2,4)),None,None)
        return value


def test_full_direction_features_leave_predictions_unchanged_and_remove_hooks():
    model=Tiny().eval()
    with torch.inference_mode():
        reference=model()
        with capture_edit_activations(model) as data:
            measured=model()
    assert torch.equal(reference,measured)
    assert len(data)==5 and all(len(calls)==2 for calls in data.values())
    assert data['blocks.0.mlp_action.3.input'][0].shape[-1]==32
    assert not model.blocks[0].out_action._forward_pre_hooks
    assert not model.blocks[0]._forward_hooks


def test_batch_snapshots_reset_capture_per_input_and_keep_compact_result_paths(tmp_path,monkeypatch):
    backend=object.__new__(FeedbackBackend)
    backend.output=tmp_path;backend.models={'original':Tiny().eval(),'edited':Tiny().eval()}
    backend._load=lambda:None
    calls=[]
    def synthetic(self,request):
        calls.append(request)
        directory=self.output/f"request_{len(list(self.output.glob('request_*'))):04d}"
        directory.mkdir()
        key=request['case_ids'][0]
        with torch.inference_mode():self.models['original']()
        return {key:{'original':dict(result_array=f'{directory.name}/snapshot.npz',array_sha256='synthetic',attention=None)}}
    monkeypatch.setattr(NativeBackend,'__call__',synthetic)
    result=backend(dict(kind='snapshot',model='original',case_ids=['s0','s1']))
    assert set(result)=={'s0','s1'} and len(calls)==2
    for value in result.values():
        entry=value['original'];path=tmp_path/entry['activation_result_array']
        with np.load(path) as arrays:assert len(arrays.files)==10
    assert 'action_chunk' not in str(result) or len(str(result))<3000
