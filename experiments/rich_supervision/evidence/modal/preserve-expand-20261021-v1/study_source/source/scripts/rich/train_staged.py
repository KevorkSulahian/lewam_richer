"""Matched dense-label, warm-head comparison; native policy inputs stay unchanged."""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256,verify_source_snapshot
from lewam.rich_supervision.finetuning import SOURCE_POLICY,SOURCE_SHA256,source_statistics
from lewam.rich_supervision.remote_runtime import validate_run_id
from lewam.rich_supervision.staged import WARM_RUN,WARM_HEAD_SHA256,ARMS


def main():
    import h5py
    import numpy as np
    import torch
    from hydra import initialize_config_dir,compose
    from torch.utils.data import DataLoader,Subset
    from lewam.train.datasets import load_frames,get_start_indices,TrajectoryDataset
    from lewam.models.module import SIGReg
    from lewam.rich_supervision.datasets import QTrajectoryDataset,load_oracle_labels
    from lewam.rich_supervision.heads import GroundingHead,grounding_loss
    from lewam.rich_supervision.reproducibility import rng_scope,state_hash,atomic_torch_save
    from lewam.rich_supervision.splits import validate_split
    from lewam.rich_supervision.transforms import stable_seed,transform_box
    from lewam.rich_supervision.staged import set_trainable,add_auxiliary_gradients
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage",type=Path,required=True);p.add_argument("--q-artifacts",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--run-id",required=True)
    args=p.parse_args();validate_run_id(args.run_id);out=args.output;out.mkdir(parents=True,exist_ok=True)
    native=importlib.import_module("scripts.train_lewam")
    torch.set_num_threads(8);torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    if not torch.cuda.is_available():raise RuntimeError("Use the bounded Modal worker")
    device="cuda";source=args.storage/"checkpoints"/SOURCE_POLICY;q=args.q_artifacts
    protected=verify_source_snapshot(ROOT,ROOT/"experiments/rich_supervision/evidence/phase0/upstream_snapshot.json")
    atomic_json(out/"native_source_verification.json",protected)
    if protected["status"]!="passed":raise ValueError("Protected native source changed")
    if file_sha256(source/"lewam_best.pt")!=SOURCE_SHA256:raise ValueError("Source checkpoint changed")
    split=json.loads((q/"split.json").read_text());validate_split(split)
    manifest=json.loads((q/"manifest.json").read_text())
    for name in ("split.json","crop_bank.npy","oracle_labels.jsonl"):
        if file_sha256(q/name)!=manifest["files"][name]["sha256"]:raise ValueError("Q artifact differs")
    if file_sha256(args.storage/"datasets/toolhang.h5")!=split["dataset_sha256"]:raise ValueError("Dataset differs")
    fingerprint=json.loads((args.storage/"decomp/toolhang/source_fingerprint.json").read_text())
    if file_sha256(args.storage/"decomp/toolhang/pixels.npy")!=fingerprint["decoded_sha256"]:raise ValueError("Decoded pixels differ")
    prior=args.storage/"results/rich_supervision/modal"/WARM_RUN/"grounding_diagnostics"
    warm=prior/"frozen_probe_lr0.001.pt"
    if file_sha256(warm)!=WARM_HEAD_SHA256:raise ValueError("Warm head differs")
    prior_manifest=json.loads((prior/"persistent_artifacts.json").read_text())
    if file_sha256(prior/"frozen_features.pt")!=prior_manifest["frozen_features.pt"]["sha256"]:raise ValueError("Frozen cache differs")
    cache=torch.load(prior/"frozen_features.pt",map_location="cpu",weights_only=False)
    labels=load_oracle_labels(q/"oracle_labels.jsonl",split)
    frames=load_frames(str(args.storage/"datasets/toolhang.h5"),["pixels"],"decomp",str(args.storage/"decomp"),False)
    images={};targets={};records={}
    for partition in ("train","validation"):
        records[partition]=cache[partition]["records"];pixels=[];boxes=[]
        for record in records[partition]:
            row=record["row"];label=labels[row];frame=frames[row]
            if label["partition"]!=partition or hashlib.sha256(frame.permute(1,2,0).contiguous().numpy().tobytes()).hexdigest()!=record["image_sha256"]:
                raise ValueError("Dense label image/partition identity differs")
            transformed=transform_box(label["bbox_xyxy"],11,11)
            if not transformed["box_valid"] or not np.allclose(transformed["box"],record["target"],atol=1e-8):raise ValueError("Dense target crop differs")
            pixels.append(frame[:,11:213,11:213]);boxes.append(record["target"])
        images[partition]=torch.stack(pixels).to(device)
        targets[partition]=torch.tensor(boxes,device=device)
    del cache
    with h5py.File(args.storage/"datasets/toolhang.h5","r") as h:raw=np.asarray(h["action"][:])
    with initialize_config_dir(version_base="1.3",config_dir=str(ROOT/"configs/train")):
        cfg=compose(config_name="tc",overrides=["seed=7",f"dataset_path={args.storage/'datasets/toolhang.h5'}",
            "run_name=staged_comparison","train.epochs=5","train.steps_per_epoch=256","train.warmup_epochs=1","train.lr=1e-5"])
    model_cfg=native.model_config(cfg,7);source_config=json.loads((source/"lewam_config.json").read_text())
    statistics=source_statistics(source_config,model_cfg,file_sha256(source/"lewam_config.json"))
    actions=((torch.from_numpy(raw).float()-torch.tensor(statistics["action_mean"]))/torch.tensor(statistics["action_std"])).half()
    starts,firsts,terminal=get_start_indices(str(args.storage/"datasets/toolhang.h5"),5)
    bank=np.load(q/"crop_bank.npy",mmap_mode="r");inventory={r["episode_id"]:r for r in split["episodes"]}
    def loader(partition,epoch,training):
        allowed=torch.tensor([inventory[k]["offset"] for k in split["partitions"][partition]])
        indices=torch.nonzero(torch.isin(firsts,allowed)).reshape(-1)
        ds=QTrajectoryDataset(TrajectoryDataset(frames,actions,starts,firsts,terminal,indices,2,1,10,1,5,"none",10),bank,
            seed=7,epoch=epoch,training=training,labels=None)
        entropy=stable_seed(7,epoch if training else 0,"train-order" if training else "validation-order")
        order=np.random.default_rng(entropy).permutation(len(ds))[:(256 if training else 32)*64]
        return DataLoader(Subset(ds,order.tolist()),batch_size=64,num_workers=2,pin_memory=True,
            generator=torch.Generator().manual_seed(entropy))
    initial=torch.load(source/"lewam_best.pt",map_location="cpu",weights_only=True)
    initial_head=torch.load(warm,map_location="cpu",weights_only=True)
    original_state_hash=state_hash(initial);original_head_hash=state_hash(initial_head)
    by_episode={}
    for i,r in enumerate(records["validation"]):by_episode.setdefault(r["episode_id"],[]).append(i)
    preview_indices=[rows[i] for rows in list(by_episode.values())[:2] for i in np.linspace(0,len(rows)-1,5).round().astype(int)]
    if len(set(preview_indices))!=10:raise ValueError("Phase preview selection differs")
    np.savez_compressed(out/"preview_images.npz",images=images["validation"][preview_indices].permute(0,2,3,1).cpu().numpy())
    atomic_json(out/"preview_rows.json",[records["validation"][i] for i in preview_indices])
    atomic_json(out/"executed_source_hashes.json",{str(path.relative_to(ROOT)):file_sha256(path) for path in
        [Path(__file__),*sorted((ROOT/"lewam/rich_supervision").glob("*.py"))]})
    normalized=lambda batch:(batch.float()/255-native._IMG_MEAN.to(device))/native._IMG_STD.to(device)
    def auxiliary(model,head,partition,indices,encoder_gradient):
        batch=images[partition][indices];target=targets[partition][indices]
        if encoder_gradient:features=model.encode(normalized(batch))
        else:
            with torch.no_grad():features=model.encode(normalized(batch))
        predicted,logits=head(features);mask=torch.ones(len(target),device=device,dtype=torch.bool)
        loss,terms=grounding_loss(predicted,logits,target,mask,mask)
        return loss,terms,predicted
    sigreg=SIGReg().to(device);outcomes=[];shared_traces=None;shared_initial_validation=None
    for arm in ARMS:
        stage=out/arm;stage.mkdir()
        policy=f"stage_{arm}_{args.run_id}";checkpoint=args.storage/"checkpoints"/policy;checkpoint.mkdir()
        with rng_scope(7,device):model=native.build_model(model_cfg).to(device)
        if not all(name in dict(model.named_modules()) for name in ("encoder.projector","encoder.kp_conv","encoder.trunk.7")):
            raise ValueError("Staged schedule does not match the actual visual architecture")
        model.load_state_dict(initial,strict=True);model.encoder.crop_size=None
        with rng_scope(9007,device):head=GroundingHead().to(device)
        head.load_state_dict(initial_head,strict=True)
        if state_hash(model.state_dict())!=original_state_hash or state_hash(head.state_dict())!=original_head_hash:raise ValueError("Warm initialization mismatch")
        body_lr=1e-5 if arm=="ordinary" else 1e-6
        optimizer=torch.optim.AdamW(model.parameters(),lr=body_lr,weight_decay=float(cfg.train.weight_decay))
        head_optimizer=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=float(cfg.train.weight_decay))
        config={"protocol":"FT_from_P","arm":arm,"fit_partition":"none" if arm=="frozen" else "train",
            "split_sha256":split["sha256"],"initial_checkpoint_sha256":SOURCE_SHA256,"initial_shared_state_sha256":original_state_hash,
            "initial_head_file_sha256":WARM_HEAD_SHA256,"initial_head_state_sha256":original_head_hash,
            "normalization_source":"unchanged_P_checkpoint","pretraining_evaluation_overlap":True,"test_evaluated":False,
            "seed":7,"policy_seed":70007,"epochs":5,"steps_per_epoch":256,"action_batch_size":64,"auxiliary_batch_size":32,
            "train_label_count":len(records["train"]),"validation_label_count":len(records["validation"]),
            "body_learning_rate":body_lr,"head_learning_rate":1e-3,"auxiliary_cap":.1,"auxiliary_sampling":"matched dense train-only, center crop",
            "batchnorm_statistics":"frozen for all arms","checkpoint_rule":"fixed_final_epoch_5",
            "head_gradient_weight":1.,"encoder_gradient_weight":"per-update cap for staged; zero for controls"}
        atomic_json(stage/"run_config.json",config);atomic_json(checkpoint/"ft_run.json",config)
        atomic_json(checkpoint/"lewam_config.json",source_config)
        def validate():
            model.eval();head.eval();total=0.;count=0;validation_trace=hashlib.sha256()
            with torch.no_grad():
                for step,(batch,meta) in enumerate(loader("validation",0,False)):
                    with rng_scope(stable_seed(7,0,step,"validation-flow"),device):_,terms,n=native.run_batch(batch,model,None,sigreg,cfg,device,False)
                    total+=terms["act"]*n;count+=n
                    for key in ("row","frame_rows","crop_ids","crop_offsets"):validation_trace.update(meta[key].numpy().tobytes())
                iou=0.;box_loss=0.;examples=len(records["validation"])
                for start in range(0,examples,64):
                    loss,terms,_=auxiliary(model,head,"validation",slice(start,start+64),False)
                    n=min(64,examples-start);iou+=float(terms["iou"])*n;box_loss+=float(loss)*n
            return {"action_loss":total/count,"action_examples":count,"box_iou":iou/examples,"box_loss":box_loss/examples,
                "box_examples":examples,"validation_trace_sha256":validation_trace.hexdigest()}
        initial_validation=validate();atomic_json(stage/"initial_validation.json",initial_validation)
        if shared_initial_validation is not None:
            for key in ("action_loss","box_iou"):
                if abs(initial_validation[key]-shared_initial_validation[key])>1e-6:raise ValueError("Initial validation differs")
        shared_initial_validation=initial_validation
        history=[];sampled=[];body_steps=0;cap_steps=0;max_ratios={"encoder":0.,"projector":0.}
        gradient_file=stage/"all_gradient_updates.jsonl"
        with gradient_file.open("w") as stream:
            for epoch in range(5):
                tick=time.monotonic();names=set_trainable(model,arm,epoch)
                model.train(arm!="frozen");model.encoder.eval();head.train()
                scale=native.lr_scale(epoch,1,5)
                for group in optimizer.param_groups:group["lr"]=body_lr*scale
                for group in head_optimizer.param_groups:group["lr"]=1e-3*scale
                dense_order=np.random.default_rng(stable_seed(7,epoch,"staged-label-order")).integers(0,len(records["train"]),size=(256,32))
                data_trace=hashlib.sha256();dense_trace=hashlib.sha256();sum_action=0.;sum_aux=0.;sum_iou=0.
                for step,(batch,meta) in enumerate(loader("train",epoch,True)):
                    optimizer.zero_grad(set_to_none=True);head_optimizer.zero_grad(set_to_none=True)
                    for key in ("row","frame_rows","crop_ids","crop_offsets"):data_trace.update(meta[key].numpy().tobytes())
                    selected=dense_order[step];dense_trace.update(selected.tobytes())
                    with torch.set_grad_enabled(bool(names)):
                        with rng_scope(stable_seed(7,epoch,step,"train-flow-dropout"),device):base,terms,n=native.run_batch(batch,model,None,sigreg,cfg,device,True)
                    if not torch.isfinite(base):raise ValueError("Nonfinite base loss")
                    base_value=float(base.detach())
                    if names:base.backward()
                    del base
                    loss,aux_terms,_=auxiliary(model,head,"train",selected,arm=="staged" and bool(names))
                    if not torch.isfinite(loss):raise ValueError("Nonfinite auxiliary loss")
                    observed=add_auxiliary_gradients(loss,model.encoder.named_parameters() if arm=="staged" else [],head.parameters(),cap=.1)
                    observed.update(epoch=epoch+1,batch=step,updates_completed=epoch*256+step,base_loss=base_value,
                        auxiliary_loss=float(loss.detach()),body_lr=body_lr*scale,head_lr=1e-3*scale,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
                    if arm=="staged" and names:
                        cap_steps+=1
                        for group in max_ratios:max_ratios[group]=max(max_ratios[group],observed[group]["weighted_ratio"])
                    stream.write(json.dumps(observed)+"\n")
                    if step<2 or (step+1)%128==0:sampled.append(observed)
                    if names:
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step();body_steps+=1
                    torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True);head_optimizer.step()
                    sum_action+=terms["act"];sum_aux+=float(loss.detach());sum_iou+=float(aux_terms["iou"])
                    del loss
                stream.flush()
                validation=validate()
                row={"epoch":epoch+1,"train_action_loss":sum_action/256,"train_box_loss":sum_aux/256,"train_box_iou":sum_iou/256,
                    "validation":validation,"action_presentations":16384,"labeled_presentations":8192,
                    "data_crop_trace_sha256":data_trace.hexdigest(),"dense_label_trace_sha256":dense_trace.hexdigest(),
                    "trainable_parameter_names":names,"body_lr":body_lr*scale,"head_lr":1e-3*scale,"elapsed_seconds":time.monotonic()-tick}
                history.append(row);atomic_json(stage/"history.json",history);atomic_json(stage/"gradient_samples.json",sampled)
                print(json.dumps({"arm":arm,"epoch":epoch+1,"validation":validation,"body_steps":body_steps,"max_capped_ratios":max_ratios}),flush=True)
        traces=[(r["data_crop_trace_sha256"],r["dense_label_trace_sha256"],r["validation"]["validation_trace_sha256"]) for r in history]
        if shared_traces is not None and traces!=shared_traces:raise ValueError("Matched action/dense-label traces differ")
        shared_traces=traces
        # Prove frozen statistics and all parameters forbidden by the schedule stayed exact.
        allowed=set(names);current=model.state_dict();forbidden=[]
        parameter_names={n for n,_ in model.named_parameters()}
        for name,value in current.items():
            if name not in parameter_names or name not in allowed:
                if not torch.equal(value.cpu(),initial[name]):forbidden.append(name)
        if forbidden:raise ValueError(f"Forbidden state changed: {forbidden[:4]}")
        if arm=="frozen":shutil.copyfile(source/"lewam_best.pt",checkpoint/"lewam_best.pt")
        else:atomic_torch_save(model.state_dict(),checkpoint/"lewam_best.pt")
        atomic_torch_save(head.state_dict(),checkpoint/"grounding_final.pt")
        atomic_torch_save({"model":model.state_dict(),"head":head.state_dict(),"optimizer":optimizer.state_dict(),
            "head_optimizer":head_optimizer.state_dict(),"history":history},checkpoint/"staged_full.pt")
        from lewam.eval.loaders import load_lewam
        reloaded,_=load_lewam(policy)
        if state_hash(reloaded.state_dict())!=state_hash(model.state_dict()):raise ValueError("Strict native reload differs")
        del reloaded
        model.eval();head.eval()
        with torch.no_grad():_,_,predicted=auxiliary(model,head,"validation",preview_indices,False)
        atomic_json(stage/"box_predictions.json",predicted.cpu().tolist())
        result={"status":"passed","arm":arm,"policy":policy,"checkpoint_dir":str(checkpoint),"history":history,
            "policy_updates":body_steps,"head_updates":1280,"initial_policy_state_sha256":original_state_hash,
            "initial_head_state_sha256":original_head_hash,"final_policy_state_sha256":state_hash(model.state_dict()),
            "final_policy_file_sha256":file_sha256(checkpoint/"lewam_best.pt"),"strict_native_reload":"passed",
            "forbidden_parameter_or_buffer_changes":forbidden,"cap_enforced_updates":cap_steps,"maximum_capped_ratios":max_ratios,
            "full_gradient_trace_path":str(gradient_file),"full_gradient_trace_sha256":file_sha256(gradient_file),
            "checkpoint_manifest":{path.name:{"sha256":file_sha256(path),"bytes":path.stat().st_size} for path in checkpoint.glob("*.pt")}}
        if arm=="frozen" and result["final_policy_file_sha256"]!=SOURCE_SHA256:raise ValueError("Frozen policy file changed")
        atomic_json(stage/"outcome.json",result);outcomes.append(result)
        del model,head,optimizer,head_optimizer,current
        torch.cuda.empty_cache()
    if file_sha256(source/"lewam_best.pt")!=SOURCE_SHA256:raise ValueError("Source mutated")
    atomic_json(out/"training_summary.json",{"status":"passed","synthetic":False,"outcomes":outcomes,
        "matched_warm_initialization_and_traces":True,"source_checkpoint_unchanged":True,"warm_head_sha256":WARM_HEAD_SHA256,
        "pretraining_evaluation_overlap":True,"generalization_claim":False,"test_evaluated":False,
        "preview_manifest":{"sha256":file_sha256(out/"preview_images.npz"),"bytes":(out/"preview_images.npz").stat().st_size}})


if __name__=="__main__":main()
