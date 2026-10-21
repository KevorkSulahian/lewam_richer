"""One phase-covered P-copy trajectory with fixed epoch-5/10/20 snapshots."""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
from pathlib import Path
from itertools import chain
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256,verify_source_snapshot
from lewam.rich_supervision.finetuning import SOURCE_POLICY,SOURCE_SHA256,source_statistics
from lewam.rich_supervision.remote_runtime import validate_run_id
from lewam.rich_supervision.staged import WARM_RUN,WARM_HEAD_SHA256
from lewam.rich_supervision.coverage import RUN_ID, EPOCHS
ARMS = ("task",)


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
    from lewam.rich_supervision.splits import validate_split,content_hash
    from lewam.rich_supervision.replay import array_sha256
    from lewam.rich_supervision.transforms import stable_seed,transform_box
    from lewam.rich_supervision.staged import set_trainable,add_auxiliary_gradients
    from lewam.rich_supervision.task_supervision import make_head,task_loss
    from lewam.rich_supervision.anchoring import action_anchor,decoded_action_drift
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage",type=Path,required=True);p.add_argument("--q-artifacts",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--run-id",required=True)
    p.add_argument("--task-labels",type=Path,required=True)
    args=p.parse_args();validate_run_id(args.run_id)
    if args.run_id!=RUN_ID:raise ValueError("Undeclared run")
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    native=importlib.import_module("scripts.train_lewam")
    torch.set_num_threads(8);torch.set_num_interop_threads(4);torch.backends.cudnn.benchmark=False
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
    task_root=args.task_labels
    if task_root.resolve()!= (out.parent/'labels').resolve():raise ValueError('Undeclared coverage label directory')
    task_manifest=json.loads((task_root/"manifest.json").read_text())
    if task_manifest["status"]!="passed" or task_manifest["split_sha256"]!=split["sha256"] or task_manifest["test_labels_generated"]:
        raise ValueError("Invalid task-label provenance")
    if file_sha256(task_root/"task_targets.npz")!=task_manifest["label_sha256"] or file_sha256(task_root/'records.json')!=task_manifest['records_sha256']:
        raise ValueError("Task labels/cache differ")
    task_arrays=np.load(task_root/"task_targets.npz");task_targets={}
    pos_weight=torch.tensor(task_manifest["pos_weight_train_only"],device=device)
    binary_mask=task_manifest['binary_loss_mask']
    if len(binary_mask)!=5 or not any(binary_mask):raise ValueError('Invalid train-derived support mask')
    task_records=json.loads((task_root/'records.json').read_text())
    for partition in ("train","validation"):
        expected=task_records[partition]
        if (task_manifest["record_identity_sha256"][partition]!=content_hash(expected)
            or task_manifest["record_counts"][partition]!=len(expected)
            or not np.array_equal(task_arrays[partition+"_rows"],[r["row"] for r in expected])):
            raise ValueError("Task-label row/crop identity differs")
        task_targets[partition]=(torch.tensor(task_arrays[partition+"_geometry"],device=device),torch.tensor(task_arrays[partition+"_binary"],device=device))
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
    task_images={}
    for partition in ('train','validation'):
        batch=[]
        for record in task_records[partition]:
            frame=frames[record['row']]
            if hashlib.sha256(frame.permute(1,2,0).contiguous().numpy().tobytes()).hexdigest()!=record['image_sha256']:
                raise ValueError('New task target/source image identity differs')
            batch.append(frame[:,11:213,11:213])
        task_images[partition]=torch.stack(batch).to(device)
    with h5py.File(args.storage/"datasets/toolhang.h5","r") as h:raw=np.asarray(h["action"][:])
    with initialize_config_dir(version_base="1.3",config_dir=str(ROOT/"configs/train")):
        cfg=compose(config_name="tc",overrides=["seed=7",f"dataset_path={args.storage/'datasets/toolhang.h5'}",
            "run_name=coverage_duration","train.epochs=20","train.steps_per_epoch=256","train.warmup_epochs=1","train.lr=1e-5"])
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
    def box_auxiliary(model,head,partition,indices,encoder_gradient):
        batch=images[partition][indices];target=targets[partition][indices]
        if encoder_gradient:features=model.encode(normalized(batch))
        else:
            with torch.no_grad():features=model.encode(normalized(batch))
        predicted,logits=head(features);mask=torch.ones(len(target),device=device,dtype=torch.bool)
        loss,terms=grounding_loss(predicted,logits,target,mask,mask)
        return loss,terms,predicted
    def task_auxiliary(model,task_head,partition,indices,encoder_gradient):
        batch=task_images[partition][indices]
        if encoder_gradient:features=model.encode(normalized(batch))
        else:
            with torch.no_grad():features=model.encode(normalized(batch))
        geometry,binary=task_targets[partition]
        predicted=task_head(features)
        loss,metrics=task_loss(predicted,geometry[indices],binary[indices],pos_weight,binary_mask)
        return loss,metrics,predicted
    with rng_scope(7,device):teacher=native.build_model(model_cfg).to(device)
    teacher.load_state_dict(initial,strict=True);teacher.encoder.crop_size=None;teacher.eval();teacher.requires_grad_(False)
    sigreg=SIGReg().to(device);outcomes=[];shared_traces=None;shared_initial_validation=None;shared_task_hash=None
    snapshots=[]
    registry={"run_id":RUN_ID,"source_sha256":SOURCE_SHA256,"candidates":{}}
    for arm in ARMS:
        stage=out/arm;stage.mkdir()
        policy=f"coverage_work_{args.run_id}";checkpoint=args.storage/"checkpoints"/policy;checkpoint.mkdir()
        with rng_scope(7,device):model=native.build_model(model_cfg).to(device)
        if not all(name in dict(model.named_modules()) for name in ("encoder.projector","encoder.kp_conv","encoder.trunk.7")):
            raise ValueError("Staged schedule does not match the actual visual architecture")
        model.load_state_dict(initial,strict=True);model.encoder.crop_size=None
        with rng_scope(9007,device):head=GroundingHead().to(device)
        head.load_state_dict(initial_head,strict=True)
        if state_hash(model.state_dict())!=original_state_hash or state_hash(head.state_dict())!=original_head_hash:raise ValueError("Warm initialization mismatch")
        with rng_scope(19007,device):task_head=make_head().to(device)
        task_initial_hash=state_hash(task_head.state_dict())
        if shared_task_hash is not None and task_initial_hash!=shared_task_hash:raise ValueError("Task head initialization differs")
        shared_task_hash=task_initial_hash
        body_lr=1e-6
        optimizer=torch.optim.AdamW(model.parameters(),lr=body_lr,weight_decay=float(cfg.train.weight_decay))
        head_optimizer=torch.optim.AdamW(chain(head.parameters(),task_head.parameters()),lr=1e-3,weight_decay=float(cfg.train.weight_decay))
        config={"protocol":"FT_from_P","arm":arm,"fit_partition":"train",
            "split_sha256":split["sha256"],"initial_checkpoint_sha256":SOURCE_SHA256,"initial_shared_state_sha256":original_state_hash,
            "initial_head_file_sha256":WARM_HEAD_SHA256,"initial_head_state_sha256":original_head_hash,
            "normalization_source":"unchanged_P_checkpoint","pretraining_evaluation_overlap":True,"test_evaluated":False,
            "seed":7,"policy_seed":70007,"epochs":20,"steps_per_epoch":256,"action_batch_size":64,"auxiliary_batch_size":32,
            "train_label_count":len(task_records["train"]),"validation_label_count":len(task_records["validation"]),
            "box_train_label_count":len(records["train"]),"box_validation_label_count":len(records["validation"]),
            "body_learning_rate":body_lr,"head_learning_rate":1e-3,"auxiliary_cap":.1,"auxiliary_sampling":"old dense box rows plus independently sampled phase-covered real task rows, center crop",
            "batchnorm_statistics":"frozen for all arms","checkpoint_rule":"fixed_epochs_5_10_20_from_one_continuous_trajectory",
            "head_gradient_weight":1.,"encoder_gradient_weight":"per-update auxiliary cap relative to native base gradients",
            "task_gradient_weight":.1,"task_head_loss_coefficient":.1,
            "task_head_initial_state_sha256":task_initial_hash,"task_label_sha256":task_manifest["label_sha256"],
            "task_binary_loss_mask":binary_mask,"excluded_binary_targets":task_manifest['excluded_binary_targets'],
            "anchor_weight":1.,"anchor_histories":16,
            "anchor_semantics":"Matched-noise inference-style flow velocity, not a guarantee of full decoded action equivalence"}
        atomic_json(stage/"run_config.json",config);atomic_json(checkpoint/"ft_run.json",config)
        atomic_json(checkpoint/"lewam_config.json",source_config)
        def validate():
            model.eval();head.eval();task_head.eval();total=0.;count=0;validation_trace=hashlib.sha256();anchor_values=[];drift=None
            with torch.no_grad():
                for step,(batch,meta) in enumerate(loader("validation",0,False)):
                    with rng_scope(stable_seed(7,0,step,"validation-flow"),device):_,terms,n=native.run_batch(batch,model,None,sigreg,cfg,device,False)
                    total+=terms["act"]*n;count+=n
                    if step<4:anchor_values.append(float(action_anchor(model,teacher,batch,stable_seed(7,0,step,"validation-anchor"),device)))
                    if step==0:drift=decoded_action_drift(model,teacher,batch,stable_seed(7,0,"validation-decoded-actions"),device,statistics["action_std"])
                    for key in ("row","frame_rows","crop_ids","crop_offsets"):validation_trace.update(meta[key].numpy().tobytes())
                iou=0.;box_loss=0.;examples=len(records["validation"]);task_metrics={};task_total=0.
                for start in range(0,examples,64):
                    loss,terms,_=box_auxiliary(model,head,"validation",slice(start,start+64),False)
                    n=min(64,examples-start);iou+=float(terms["iou"])*n;box_loss+=float(loss)*n
                task_examples=len(task_records['validation']);confusion=torch.zeros(5,4,device=device,dtype=torch.int64)
                for start in range(0,task_examples,64):
                    task_value,task_terms,predicted=task_auxiliary(model,task_head,'validation',slice(start,start+64),False)
                    truth=task_targets['validation'][1][start:start+64]>.5;positive=predicted[:,15:]>0
                    confusion+=torch.stack([(positive&truth).sum(0),((~positive)&(~truth)).sum(0),
                        (positive&(~truth)).sum(0),((~positive)&truth).sum(0)],dim=1)
                    n=min(64,task_examples-start);task_total+=float(task_value)*n
                    for key,value in task_terms.items():task_metrics[key]=task_metrics.get(key,0.)+value*n
            return {"action_loss":total/count,"action_examples":count,"box_iou":iou/examples,"box_loss":box_loss/examples,
                "box_examples":examples,"validation_trace_sha256":validation_trace.hexdigest(),
                "task_loss":task_total/task_examples,"task_examples":task_examples,"task_metrics":{k:v/task_examples for k,v in task_metrics.items()},
                "binary_confusion_tp_tn_fp_fn":confusion.cpu().tolist(),"binary_threshold_logit":0.,
                "anchor_velocity_mse":sum(anchor_values)/len(anchor_values),"decoded_action_drift":drift}
        initial_validation=validate();atomic_json(stage/"initial_validation.json",initial_validation)
        if shared_initial_validation is not None:
            for key in ("action_loss","box_iou"):
                if abs(initial_validation[key]-shared_initial_validation[key])>1e-6:raise ValueError("Initial validation differs")
        shared_initial_validation=initial_validation
        history=[];sampled=[];body_steps=0;cap_steps=0;max_ratios={"encoder":0.,"projector":0.}
        gradient_file=stage/"all_gradient_updates.jsonl"
        with gradient_file.open("w") as stream:
            for epoch in range(20):
                tick=time.monotonic();names=set_trainable(model,"staged",min(epoch,4))
                model.train();model.encoder.eval();head.train();task_head.train()
                scale=1.  # Same LR at both short and long snapshots; no horizon-dependent decay.
                for group in optimizer.param_groups:group["lr"]=body_lr*scale
                for group in head_optimizer.param_groups:group["lr"]=1e-3*scale
                dense_order=np.random.default_rng(stable_seed(7,epoch,"staged-label-order")).integers(0,len(records["train"]),size=(256,32))
                task_order=np.random.default_rng(stable_seed(7,epoch,"coverage-task-order")).integers(0,len(task_records["train"]),size=(256,32))
                task_trace=hashlib.sha256()
                data_trace=hashlib.sha256();dense_trace=hashlib.sha256();sum_action=0.;sum_aux=0.;sum_iou=0.;sum_anchor=0.;sum_task=0.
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
                    task_selected=task_order[step];task_trace.update(task_selected.tobytes())
                    box_value,aux_terms,_=box_auxiliary(model,head,"train",selected,bool(names))
                    task_tensor,task_terms,_=task_auxiliary(model,task_head,"train",task_selected,bool(names))
                    task_value=float(task_tensor.detach());loss=box_value+.1*task_tensor
                    del box_value,task_tensor
                    if not torch.isfinite(loss):raise ValueError("Nonfinite auxiliary loss")
                    observed=add_auxiliary_gradients(loss,model.encoder.named_parameters(),chain(head.parameters(),task_head.parameters()),cap=.1)
                    with torch.set_grad_enabled(bool(names) and arm!="recipe"):
                        anchor=action_anchor(model,teacher,batch,stable_seed(7,epoch,step,"anchor-flow"),device)
                    if not torch.isfinite(anchor):raise ValueError("Nonfinite reference penalty")
                    if names and arm!="recipe":anchor.backward()
                    anchor_value=float(anchor.detach());del anchor
                    observed.update(epoch=epoch+1,batch=step,updates_completed=epoch*256+step,base_loss=base_value,
                        auxiliary_loss=float(loss.detach()),task_loss=task_value,task_metrics=task_terms,anchor_velocity_mse=anchor_value,anchor_weight=config["anchor_weight"],body_lr=body_lr*scale,head_lr=1e-3*scale,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
                    if names:
                        cap_steps+=1
                        for group in max_ratios:max_ratios[group]=max(max_ratios[group],observed[group]["weighted_ratio"])
                    stream.write(json.dumps(observed)+"\n")
                    if step<2 or (step+1)%128==0:sampled.append(observed)
                    if names:
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step();body_steps+=1
                    torch.nn.utils.clip_grad_norm_(list(chain(head.parameters(),task_head.parameters())),1.,error_if_nonfinite=True);head_optimizer.step()
                    sum_action+=terms["act"];sum_aux+=float(loss.detach());sum_iou+=float(aux_terms["iou"]);sum_anchor+=anchor_value;sum_task+=task_value
                    del loss
                stream.flush()
                validation=validate()
                row={"epoch":epoch+1,"train_action_loss":sum_action/256,"train_combined_auxiliary_loss":sum_aux/256,"train_task_loss":sum_task/256,"train_anchor_velocity_mse":sum_anchor/256,"train_box_iou":sum_iou/256,
                    "validation":validation,"action_presentations":16384,"labeled_presentations":8192,
                    "data_crop_trace_sha256":data_trace.hexdigest(),"dense_label_trace_sha256":dense_trace.hexdigest(),"task_label_trace_sha256":task_trace.hexdigest(),
                    "trainable_parameter_names":names,"body_lr":body_lr*scale,"head_lr":1e-3*scale,"elapsed_seconds":time.monotonic()-tick}
                history.append(row);atomic_json(stage/"history.json",history);atomic_json(stage/"gradient_samples.json",sampled)
                print(json.dumps({"arm":arm,"epoch":epoch+1,"validation":validation,"body_steps":body_steps,"max_capped_ratios":max_ratios}),flush=True)
                if epoch+1 in EPOCHS:
                    label=f'e{epoch+1}'
                    policy=f'coverage_{label}_{args.run_id}'
                    destination=args.storage/'checkpoints'/policy
                    destination.mkdir(parents=True,exist_ok=False)
                    current=model.state_dict();parameter_names={n for n,_ in model.named_parameters()}
                    forbidden=[name for name,value in current.items()
                        if (name not in parameter_names or name not in set(names)) and not torch.equal(value.cpu(),initial[name])]
                    if forbidden:raise ValueError(f'Forbidden state changed: {forbidden[:4]}')
                    if state_hash(teacher.state_dict())!=original_state_hash or any(p.grad is not None for p in teacher.parameters()):
                        raise ValueError('Frozen teacher changed')
                    atomic_json(destination/'lewam_config.json',source_config)
                    atomic_json(destination/'ft_run.json',{**config,'evaluated_epoch':epoch+1,'policy_updates':body_steps})
                    atomic_torch_save(model.state_dict(),destination/'lewam_best.pt')
                    atomic_torch_save(head.state_dict(),destination/'grounding_final.pt')
                    atomic_torch_save(task_head.state_dict(),destination/'task_head_final.pt')
                    atomic_torch_save({'model':model.state_dict(),'head':head.state_dict(),'task_head':task_head.state_dict(),
                        'optimizer':optimizer.state_dict(),'head_optimizer':head_optimizer.state_dict(),'history':history},destination/'coverage_full.pt')
                    from lewam.eval.loaders import load_lewam
                    reloaded,_=load_lewam(policy)
                    if state_hash(reloaded.state_dict())!=state_hash(model.state_dict()):raise ValueError('Native reload differs')
                    del reloaded
                    entry={'policy':policy,'sha256':file_sha256(destination/'lewam_best.pt'),
                        'state_sha256':state_hash(model.state_dict()),'epoch':epoch+1,'policy_updates':body_steps,
                        'head_updates':(epoch+1)*256,'strict_native_reload':'passed','forbidden_state_changes':forbidden,
                        'maximum_capped_ratios':dict(max_ratios),'validation':validation,
                        'checkpoint_manifest':{path.name:{'sha256':file_sha256(path),'bytes':path.stat().st_size} for path in destination.glob('*.pt')}}
                    registry['candidates'][label]=entry
                    atomic_json(out.parent/'checkpoints.json',registry)
                    atomic_json(stage/f'{label}_snapshot.json',entry)
                    snapshots.append(entry)
        if file_sha256(source/'lewam_best.pt')!=SOURCE_SHA256:raise ValueError('Source mutated')
        atomic_json(stage/'outcome.json',{'status':'passed','policy_updates':body_steps,'head_updates':5120,
            'initial_policy_state_sha256':original_state_hash,'full_gradient_trace_sha256':file_sha256(gradient_file),
            'maximum_capped_ratios':max_ratios,'snapshots':snapshots})
    atomic_json(out/'training_summary.json',{'status':'passed','synthetic':False,'snapshots':snapshots,
        'source_checkpoint_unchanged':True,'warm_head_sha256':WARM_HEAD_SHA256,
        'task_label_sha256':task_manifest['label_sha256'],'teacher_state_unchanged':True,
        'pretraining_evaluation_overlap':True,'test_evaluated':False,'epochs':20,
        'short_snapshot_is_exact_training_prefix':True,'learning_rate_schedule':'constant',
        'full_gradient_trace_sha256':file_sha256(gradient_file)})



if __name__=="__main__":main()
