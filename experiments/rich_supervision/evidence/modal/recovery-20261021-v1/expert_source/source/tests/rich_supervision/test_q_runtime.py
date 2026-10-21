"""Torch integration invariants; execute in the pinned Modal image."""
import hashlib
import numpy as np
import pytest
torch=pytest.importorskip("torch",reason="Run Torch integration in the pinned Modal runtime")
from lewam.rich_supervision.datasets import QTrajectoryDataset
from lewam.rich_supervision.heads import GroundingHead,grounding_loss
from lewam.rich_supervision.reproducibility import rng_scope,state_hash,rng_state,restore_rng,atomic_torch_save


def test_q_history_future_crop_identity_and_label_source_hash():
    class Native:
        frames=torch.arange(12*3*224*224,dtype=torch.int64).remainder(251).to(torch.uint8).reshape(12,3,224,224)
        possible_starts=torch.tensor([0]);frame_starts=torch.tensor([4]);ep_starts=torch.tensor([0]);frames_to_terminal=torch.tensor([7])
        history_len=2;history_stride=1;num_states=1;frameskip=5
        def __len__(self):return 1
        def __getitem__(self,i):
            return (self.frames[[3,4]],torch.zeros(2,dtype=torch.bool),torch.zeros(10,7),torch.ones(10),
                    self.frames[[9]],torch.ones(1),torch.zeros(0,dtype=torch.uint8),torch.tensor(0.))
    native=Native();bank=np.full((12,4,2),11,dtype=np.uint8)
    digest=hashlib.sha256(native.frames[4].permute(1,2,0).contiguous().numpy().tobytes()).hexdigest()
    labels={4:{"bbox_xyxy":[20,30,50,70],"image_sha256":digest}}
    ds=QTrajectoryDataset(native,bank,seed=7,epoch=2,training=False,labels=labels)
    batch,meta=ds[0]
    assert meta["frame_rows"].tolist()==[3,4,9]
    assert meta["crop_ids"].tolist()==[0,0,0]
    assert torch.equal(batch[0][1],native.frames[4,:,11:213,11:213])
    assert torch.equal(batch[4][0],native.frames[9,:,11:213,11:213])
    assert torch.allclose(meta["box"],torch.tensor([9,19,39,59])/202)
    labels[4]["image_sha256"]="wrong"
    with pytest.raises(ValueError):ds[0]


def test_missing_targets_have_zero_gradient_and_valid_target_reaches_final_latent():
    torch.manual_seed(9);head=GroundingHead(12)
    latent=torch.randn(3,12,requires_grad=True);boxes,logits=head(latent)
    target=torch.tensor([[.1,.2,.3,.4]]*3)
    false=torch.zeros(3,dtype=torch.bool)
    empty,_=grounding_loss(boxes,logits,target,false,false)
    empty.backward(retain_graph=True)
    assert latent.grad.abs().sum()==0
    latent.grad=None
    loss,_=grounding_loss(boxes,logits,target,~false,~false)
    loss.backward()
    assert torch.isfinite(latent.grad).all() and latent.grad.abs().sum()>0


def test_auxiliary_initialization_does_not_change_shared_rng_or_parameters():
    torch.manual_seed(7);before=torch.get_rng_state().clone()
    with rng_scope(9007):GroundingHead(12)
    assert torch.equal(before,torch.get_rng_state())
    with rng_scope(7):a=torch.nn.Linear(12,6)
    with rng_scope(7):b=torch.nn.Linear(12,6)
    assert state_hash(a.state_dict())==state_hash(b.state_dict())


def test_epoch_boundary_resume_reproduces_next_optimizer_update(tmp_path):
    torch.manual_seed(7)
    model=torch.nn.Linear(3,2);optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
    def step():
        optimizer.zero_grad();loss=model(torch.rand(5,3)).square().sum();loss.backward();optimizer.step()
    step()
    atomic_torch_save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"rng":rng_state()},tmp_path/"epoch.pt")
    step();expected=state_hash(model.state_dict())
    state=torch.load(tmp_path/"epoch.pt",weights_only=False)
    model.load_state_dict(state["model"],strict=True);optimizer.load_state_dict(state["optimizer"]);restore_rng(state["rng"])
    step();assert state_hash(model.state_dict())==expected
