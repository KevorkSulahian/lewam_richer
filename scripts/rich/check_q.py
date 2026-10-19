"""Real-data CPU check of native loss equivalence and the final-latent gradient."""
from pathlib import Path
import argparse
import importlib
import json
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def main():
    import h5py
    import numpy as np
    import torch
    from hydra import initialize_config_dir,compose
    from torch.utils.data import DataLoader
    from lewam.train.datasets import load_frames,get_start_indices,TrajectoryDataset
    from lewam.models.module import SIGReg
    from lewam.rich_supervision.datasets import QTrajectoryDataset,load_oracle_labels
    from lewam.rich_supervision.heads import GroundingHead,grounding_loss,gradient_norm
    from lewam.rich_supervision.reproducibility import rng_scope,state_hash
    from lewam.rich_supervision.provenance import atomic_json
    p=argparse.ArgumentParser();p.add_argument("--storage",type=Path,required=True);p.add_argument("--q-artifacts",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--init-policy")
    args=p.parse_args();torch.set_num_threads(4)
    native=importlib.import_module("scripts.train_lewam")
    dataset_path=args.storage/"datasets/toolhang.h5"
    with initialize_config_dir(version_base="1.3",config_dir=str(ROOT/"configs/train")):
        cfg=compose(config_name="tc",overrides=["seed=7",f"dataset_path={dataset_path}","run_name=q_cpu_check"])
    split=json.loads((args.q_artifacts/"split.json").read_text())
    stats=json.loads((args.q_artifacts/"action_statistics.json").read_text())
    source_state=None;source_digest=None
    if args.init_policy:
        from lewam.rich_supervision.finetuning import SOURCE_POLICY,SOURCE_SHA256,source_statistics
        from lewam.rich_supervision.provenance import file_sha256
        if args.init_policy!=SOURCE_POLICY:raise ValueError("Unexpected source policy")
        source=args.storage/"checkpoints"/args.init_policy
        if file_sha256(source/"lewam_best.pt")!=SOURCE_SHA256:raise ValueError("Pretrained weights differ")
        stats=source_statistics(json.loads((source/"lewam_config.json").read_text()),native.model_config(cfg,7),file_sha256(source/"lewam_config.json"))
        source_state=torch.load(source/"lewam_best.pt",map_location="cpu",weights_only=True)
        source_digest=state_hash(source_state)
    labels=load_oracle_labels(args.q_artifacts/"oracle_labels.jsonl",split)
    rows=sorted(r for r,label in labels.items() if label["partition"]=="train" and label["bbox_xyxy"] is not None)[:2]
    dataset_path=args.storage/"datasets/toolhang.h5"
    frames=load_frames(str(dataset_path),["pixels"],"decomp",str(args.storage/"decomp"),False)
    with h5py.File(dataset_path,"r") as h:raw=torch.from_numpy(np.asarray(h["action"][:]))
    actions=((raw-torch.tensor(stats["action_mean"]))/torch.tensor(stats["action_std"])).half()
    starts,firsts,terminals=get_start_indices(str(dataset_path),5)
    selected=torch.tensor([int(torch.nonzero(starts==row)[0]) for row in rows])
    ds=TrajectoryDataset(frames,actions,starts,firsts,terminals,selected,2,1,10,1,5,"none",10)
    qds=QTrajectoryDataset(ds,np.load(args.q_artifacts/"crop_bank.npy",mmap_mode="r"),seed=7,epoch=0,training=False,labels=labels)
    batch,meta=next(iter(DataLoader(qds,batch_size=2)))
    if not meta["box_mask"].any():raise ValueError("No retained real oracle targets in smoke")
    with rng_scope(7):a=native.build_model(native.model_config(cfg,7))
    with rng_scope(7):b=native.build_model(native.model_config(cfg,7))
    fresh_digest=state_hash(a.state_dict())
    if source_state is not None:
        a.load_state_dict(source_state,strict=True);b.load_state_dict(source_state,strict=True)
        assert state_hash(a.state_dict())==source_digest and source_digest!=fresh_digest
    initial_equal=state_hash(a.state_dict())==state_hash(b.state_dict())
    a.encoder.crop_size=None;b.encoder.crop_size=None
    with rng_scope(9007):head=GroundingHead()
    # A disabled auxiliary branch must retain the base objective and gradients.
    a.train();b.train();capture=[]
    handle=b.encoder.register_forward_hook(lambda module,inputs,result:capture.append(result))
    with rng_scope(123):base_a,_,_=native.run_batch(batch,a,None,SIGReg(),cfg,"cpu",True)
    with rng_scope(123):base_b,_,_=native.run_batch(batch,b,None,SIGReg(),cfg,"cpu",True)
    torch.testing.assert_close(base_a,base_b,rtol=0,atol=1e-7)
    base_a.backward();base_b.backward(retain_graph=True)
    max_difference=0.
    for p1,p2 in zip(a.parameters(),b.parameters()):
        if p1.grad is not None:
            torch.testing.assert_close(p1.grad,p2.grad,rtol=1e-6,atol=1e-7)
            max_difference=max(max_difference,float((p1.grad-p2.grad).abs().max()))
    current=capture[0][:4].reshape(2,2,-1)[:,-1]
    box,logits=head(current)
    aux,terms=grounding_loss(box,logits,meta["box"],meta["box_mask"],meta["presence_known"])
    norm=float(gradient_norm(aux,b.encoder.projector.parameters()))
    if not initial_equal or not torch.isfinite(aux) or norm<=0:raise ValueError("Real Q forward/gradient invariant failed")
    handle.remove()
    receipt={"status":"passed","synthetic":False,"device":"cpu","source_rows":rows,
        "shared_initialization_equal":initial_equal,"source_policy":args.init_policy,
        "source_state_sha256":source_digest,"fresh_state_sha256":fresh_digest,
        "normalization_source":"unchanged_P_checkpoint" if args.init_policy else "Q_training_only","base_losses":[float(base_a.detach()),float(base_b.detach())],
        "disabled_auxiliary_max_gradient_difference":max_difference,"auxiliary_loss":float(aux.detach()),
        "final_latent_projector_gradient_norm":norm,"valid_boxes":terms["valid_boxes"],
        "history_shape":list(batch[0].shape),"future_shape":list(batch[4].shape),"split_sha256":split["sha256"]}
    atomic_json(args.output/"real_data_smoke.json",receipt)
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":main()
