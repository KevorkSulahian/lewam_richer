"""Bounded, paired Q A/B-oracle fits using the pinned native base objective."""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.splits import validate_split,content_hash
from lewam.rich_supervision.transforms import stable_seed


def main():
    import h5py
    import numpy as np
    import torch
    from hydra import initialize_config_dir,compose
    from torch.utils.data import DataLoader,Subset
    from lewam.train.datasets import load_frames,get_start_indices,TrajectoryDataset
    from lewam.models.module import SIGReg
    from lewam.rich_supervision.datasets import QTrajectoryDataset,load_oracle_labels
    from lewam.rich_supervision.heads import GroundingHead,grounding_loss,gradient_norm
    from lewam.rich_supervision.reproducibility import rng_scope,state_hash,rng_state,restore_rng,atomic_torch_save
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q-artifacts",type=Path,required=True)
    parser.add_argument("--storage",type=Path,required=True)
    parser.add_argument("--run-name",required=True)
    parser.add_argument("--arm",choices=["A","B-oracle"],required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--epochs",type=int,default=5)
    parser.add_argument("--steps",type=int,default=256)
    parser.add_argument("--overfit",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--init-policy",help="Continue the pinned P checkpoint; separate FT_from_P protocol")
    parser.add_argument("--head-lr",type=float,help="Separate training-only grounding-head rate for FT diagnostics")
    parser.add_argument("--gradient-every",type=int,default=0,help="Observe pre-clip loss gradients at this interval")
    args=parser.parse_args()
    from lewam.rich_supervision.remote_runtime import validate_run_id
    validate_run_id(args.run_name)
    if args.head_lr is not None and (not args.init_policy or args.arm!="B-oracle" or not 1e-6<=args.head_lr<=1e-3):
        raise ValueError("Separate head rate requires pretrained B-oracle and bounds [1e-6,1e-3]")
    if not 0<=args.gradient_every<=256:raise ValueError("Gradient observation interval must be 0..256")
    if not 1<=args.epochs<=(20 if args.init_policy else 10) or not 1<=args.steps<=256:raise ValueError("Run bounds exceeded")
    if args.init_policy and args.overfit:raise ValueError("The fine-tuning run reuses the passed oracle gate; no overfit on P weights")
    q=args.q_artifacts;out=args.output;out.mkdir(parents=True,exist_ok=True)
    split=json.loads((q/"split.json").read_text());validate_split(split)
    statistics=json.loads((q/"action_statistics.json").read_text())
    manifest=json.loads((q/"manifest.json").read_text())
    if manifest["status"]!="passed" or statistics["split_sha256"]!=split["sha256"]:
        raise ValueError("Q preparation gate is incomplete")
    for name in ["split.json","action_statistics.json","crop_bank.npy"]+(["oracle_labels.jsonl"] if args.arm=="B-oracle" or args.overfit else []):
        if file_sha256(q/name)!=manifest["files"][name]["sha256"]:raise ValueError(f"Changed Q artifact: {name}")
    native=importlib.import_module("scripts.train_lewam")
    with initialize_config_dir(version_base="1.3",config_dir=str(ROOT/"configs/train")):
        cfg=compose(config_name="tc",overrides=["seed=7",f"dataset_path={args.storage/'datasets/toolhang.h5'}",f"run_name={args.run_name}",
            f"train.epochs={args.epochs}",f"train.steps_per_epoch={args.steps}",f"resume={str(args.resume).lower()}",
            "train.warmup_epochs=1","data.load_in_ram=false","data.num_workers=2"]+(["train.lr=1e-5"] if args.init_policy else []))
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    device="cuda" if torch.cuda.is_available() else "cpu"
    if device!="cuda":raise RuntimeError("Training pilot requires the bounded Modal GPU worker")
    frames=load_frames(str(args.storage/"datasets/toolhang.h5"),["pixels"],"decomp",str(args.storage/"decomp"),False)
    fingerprint=json.loads((args.storage/"decomp/toolhang/source_fingerprint.json").read_text())
    if file_sha256(args.storage/"decomp/toolhang/pixels.npy")!=fingerprint["decoded_sha256"]:
        raise ValueError("Decoded image source changed")
    with h5py.File(args.storage/"datasets/toolhang.h5","r") as h:raw=np.asarray(h["action"][:])
    model_cfg=native.model_config(cfg,7)
    source_config=None;source_weights=None;source_state_hash=None
    if args.init_policy:
        from lewam.rich_supervision.finetuning import SOURCE_POLICY,SOURCE_SHA256,source_statistics
        if args.init_policy!=SOURCE_POLICY:raise ValueError("Only the pinned completed P checkpoint is authorized")
        source_dir=args.storage/"checkpoints"/args.init_policy
        source_weights=source_dir/"lewam_best.pt"
        if file_sha256(source_weights)!=SOURCE_SHA256:raise ValueError("Pretrained checkpoint hash differs")
        source_config=json.loads((source_dir/"lewam_config.json").read_text())
        statistics=source_statistics(source_config,model_cfg,file_sha256(source_dir/"lewam_config.json"))
    mean=torch.tensor(statistics["action_mean"]);std=torch.tensor(statistics["action_std"])
    actions=((torch.from_numpy(raw).float()-mean)/std).half()
    starts,firsts,to_terminal=get_start_indices(str(args.storage/"datasets/toolhang.h5"),5)
    bank=np.load(q/"crop_bank.npy",mmap_mode="r")
    labels=load_oracle_labels(q/"oracle_labels.jsonl",split) if args.arm=="B-oracle" or args.overfit else None
    inventories={e["episode_id"]:e for e in split["episodes"]}
    def make_dataset(partition,epoch,training):
        allowed=torch.tensor([inventories[key]["offset"] for key in split["partitions"][partition]])
        indices=torch.nonzero(torch.isin(firsts,allowed)).reshape(-1)
        original=TrajectoryDataset(frames,actions,starts,firsts,to_terminal,indices,2,1,10,1,5,"none",10)
        return QTrajectoryDataset(original,bank,seed=7,epoch=epoch,training=training,labels=labels)
    with rng_scope(7,device):model=native.build_model(model_cfg).to(device)
    if source_weights:
        source_state=torch.load(source_weights,map_location=device,weights_only=True)
        source_state_hash=state_hash(source_state)
        model.load_state_dict(source_state,strict=True)
        del source_state
    model.encoder.crop_size=None  # Q has already applied its recorded 202px crop.
    initial_state={k:v.detach().clone() for k,v in model.state_dict().items()}
    initial_hash=state_hash(initial_state)
    if source_state_hash and initial_hash!=source_state_hash:raise ValueError("Loaded parameters differ from source checkpoint")
    with rng_scope(9007,device):head=GroundingHead().to(device) if args.arm=="B-oracle" or args.overfit else None
    def metadata_targets(meta):
        return {key:meta[key].to(device) for key in ("box","box_mask","presence_known")}
    if args.overfit:
        eligible=sorted(row for row,label in labels.items() if label["partition"]=="train" and label["bbox_xyxy"] is not None)[:8]
        if len(eligible)!=8:raise ValueError("Insufficient verified overfit examples")
        from lewam.rich_supervision.transforms import transform_box
        images=torch.stack([frames[row][:,11:213,11:213] for row in eligible]).to(device)
        images=(images.float()/255-native._IMG_MEAN.to(device))/native._IMG_STD.to(device)
        targets=[transform_box(labels[row]["bbox_xyxy"],11,11) for row in eligible]
        boxes=torch.tensor([t["box"] for t in targets],device=device)
        mask=torch.tensor([t["box_valid"] for t in targets],device=device)
        presence=torch.tensor([t["presence_known"] for t in targets],device=device)
        if int(mask.sum())<4:raise ValueError("Too few retained oracle boxes in overfit crop")
        optimizer=torch.optim.AdamW(list(model.encoder.parameters())+list(head.parameters()),lr=1e-3)
        trace=[];model.train();head.train()
        for step in range(128):
            optimizer.zero_grad(set_to_none=True)
            predicted,logits=head(model.encode(images))
            loss,terms=grounding_loss(predicted,logits,boxes,mask,presence)
            if step==0:
                norm=float(gradient_norm(loss,model.encoder.projector.parameters()))
                if norm<=0:raise ValueError("Auxiliary objective does not reach the final latent projector")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.encoder.parameters(),1);optimizer.step()
            trace.append({"step":step,"loss":float(loss.detach()),"iou":float(terms["iou"])})
        start=float(np.mean([r["loss"] for r in trace[:8]]));end=float(np.mean([r["loss"] for r in trace[-8:]]))
        receipt={"status":"passed" if np.isfinite(end) and end<.5*start else "failed","synthetic":False,
            "discarded_fit":True,"examples":8,"steps":128,"initial_loss":start,"final_loss":end,
            "final_projector_gradient_norm":norm,"trace":trace,"source_rows":eligible}
        atomic_json(out/"overfit.json",receipt)
        if receipt["status"]!="passed":raise ValueError("One-batch overfit gate failed")
        return
    groups=native.build_param_groups(model,None,cfg.train)
    if head is not None:groups.append({"params":list(head.parameters()),"lr":args.head_lr if args.head_lr is not None else cfg.train.lr,"name":"grounding"})
    parameters=[p for group in groups for p in group["params"]]
    if len({id(p) for p in parameters})!=len(parameters):raise ValueError("Duplicated optimizer parameters")
    if {id(p) for p in parameters}!={id(p) for p in model.parameters()}|({id(p) for p in head.parameters()} if head else set()):
        raise ValueError("Optimizer misses model/head parameters")
    optimizer=torch.optim.AdamW(groups,lr=cfg.train.lr,weight_decay=cfg.train.weight_decay)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda epoch:native.lr_scale(epoch,1,args.epochs))
    sigreg=SIGReg().to(device)
    captured=[]
    hook=model.encoder.register_forward_hook(lambda module,inputs,result:captured.append(result)) if head else None
    def run(batch,meta,*,training,seed):
        captured.clear()
        with rng_scope(seed,device):
            base,terms,count=native.run_batch(batch,model,None,sigreg,cfg,device,training)
        aux=base*0;aux_terms={"box":aux,"iou":aux.detach(),"valid_boxes":0,"known_presence":0,"presence":aux}
        if head:
            if len(captured)!=1 or len(captured[0])!=count*3:raise ValueError("Unexpected native encoder flatten order")
            current=captured[0][:count*2].reshape(count,2,-1)[:,-1]
            predicted,logits=head(current)
            target=metadata_targets(meta)
            aux,aux_terms=grounding_loss(predicted,logits,target["box"],target["box_mask"],target["presence_known"])
        return base,aux,terms,aux_terms,count
    def loader(partition,epoch,training):
        ds=make_dataset(partition,epoch,training)
        entropy=stable_seed(7,epoch if training else 0,"train-order" if training else "validation-order")
        order=np.random.default_rng(entropy).permutation(len(ds))[:(args.steps if training else 32)*64]
        return DataLoader(Subset(ds,order.tolist()),batch_size=64,shuffle=False,num_workers=2,pin_memory=True,
            prefetch_factor=2,generator=torch.Generator().manual_seed(entropy))
    weight=0.;diagnostic={"auxiliary_weight":0.,"label_source":"none"}
    if head:
        model.train();head.train()
        for diagnostic_step,(batch,meta) in enumerate(loader("train",0,True)):
            if meta["box_mask"].any():
                base,aux,_,_,_=run(batch,meta,training=True,seed=stable_seed(7,"gradient-calibration"))
                base_norm=float(gradient_norm(base,model.encoder.parameters()))
                aux_norm=float(gradient_norm(aux,model.encoder.parameters()))
                if not np.isfinite(aux_norm) or aux_norm<=0:raise ValueError("No finite auxiliary encoder gradient")
                weight=float(np.clip(.1*base_norm/aux_norm,1e-4,1.))
                diagnostic={"auxiliary_weight":weight,"base_encoder_norm":base_norm,"aux_encoder_norm":aux_norm,
                    "target_ratio":.1,"realized_ratio":weight*aux_norm/max(base_norm,1e-12),
                    "label_source":"simulator_geometry_not_human_gold","sample_rows":meta["row"].tolist()}
                break
            if diagnostic_step>=15:raise ValueError("Grounding coverage too sparse for calibration")
        if weight<=0:raise ValueError("No calibrated auxiliary coefficient")
        model.load_state_dict(initial_state,strict=True)
        del base,aux  # Free diagnostic activations before the first training forward.
    captured.clear();del initial_state
    checkpoint=args.storage/"checkpoints"/args.run_name
    checkpoint.mkdir(parents=True,exist_ok=args.resume)
    run_config={"schema_version":1,"protocol":"Q","arm":args.arm,"seed":7,"fit_partition":"train",
        "split_sha256":split["sha256"],"statistics_sha256":statistics["sha256"],"data_manifest_sha256":file_sha256(q/"manifest.json"),
        "initial_shared_state_sha256":initial_hash,"epochs":args.epochs,"steps_per_epoch":args.steps,
        "batch_size":64,"learning_rate":float(cfg.train.lr),"precision":"fp32","auxiliary_weight":weight,
        "crop_bank_sha256":manifest["files"]["crop_bank.npy"]["sha256"],"train_script_sha256":file_sha256(Path(__file__))}
    run_config["extension_source_sha256"]=content_hash({name:file_sha256(ROOT/"lewam/rich_supervision"/name)
        for name in (("datasets.py","heads.py","reproducibility.py","splits.py","transforms.py")+(("finetuning.py",) if args.init_policy else ()))})
    run_config["runtime"]={"torch":torch.__version__,"cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0)}
    run_config["auxiliary_parameters"]=sum(p.numel() for p in head.parameters()) if head else 0
    if args.head_lr is not None or args.gradient_every:
        run_config.update(head_learning_rate=args.head_lr if args.head_lr is not None else float(cfg.train.lr),
            gradient_observation_interval=args.gradient_every,diagnostic_run=True)
    run_config["validation_batches"]=32
    run_config["seeds"]={"shared_initialization":7,"auxiliary_initialization":9007,"crop_bank":20261018,
        "pilot_policy":70007,"base_noise":"stable_seed(7, epoch, batch, train-flow-dropout)",
        "validation_noise":"stable_seed(7, 0, batch, validation-flow)"}
    if args.init_policy:
        run_config.update(protocol="FT_from_P",initial_checkpoint=args.init_policy,initial_checkpoint_sha256=SOURCE_SHA256,
            source_state_sha256=source_state_hash,normalization_source="unchanged_P_checkpoint",
            source_config_sha256=statistics["source_config_sha256"],pretraining_evaluation_overlap=True,
            generalization_claim=False,optimizer_initialization="fresh_AdamW_no_pretraining_moments")
    config_hash=content_hash(run_config)
    atomic_json(checkpoint/("ft_run.json" if args.init_policy else "q_run.json"),run_config)
    from omegaconf import OmegaConf
    (checkpoint/"native_train_config.yaml").write_text("# Base objective/model settings; partition, crop and provenance contracts are in the run metadata JSON.\n"+OmegaConf.to_yaml(cfg,resolve=True))
    atomic_json(checkpoint/"lewam_config.json",source_config if args.init_policy else {**model_cfg,"action_mean":statistics["action_mean"],"action_std":statistics["action_std"]})
    atomic_json(out/"run_config.json",{**run_config,"config_sha256":config_hash})
    atomic_json(out/"gradient_calibration.json",diagnostic)
    best=float("inf");start_epoch=0;history=[]
    if args.resume:
        state=torch.load(checkpoint/"q_full.pt",map_location=device,weights_only=False)
        if state["config_sha256"]!=config_hash:raise ValueError("Resume configuration/input hashes differ")
        model.load_state_dict(state["model"],strict=True)
        if head:head.load_state_dict(state["head"],strict=True)
        optimizer.load_state_dict(state["optimizer"]);scheduler.load_state_dict(state["scheduler"]);restore_rng(state["rng"])
        start_epoch=state["epoch"]+1;best=state["best_validation_action_loss"];history=state["history"]
    if args.init_policy and not args.resume:
        model.eval()
        if head:head.eval()
        initial_sum=0.;initial_count=0
        with torch.no_grad():
            for step,(batch,meta) in enumerate(loader("validation",0,False)):
                base,aux,terms,aux_terms,n=run(batch,meta,training=False,seed=stable_seed(7,0,step,"validation-flow"))
                initial_sum+=terms["act"]*n;initial_count+=n
        atomic_json(out/"initial_validation.json",{"status":"passed","action_loss":initial_sum/initial_count,
            "examples":initial_count,"source_state_sha256":initial_hash,"normalization_source":"unchanged_P_checkpoint"})
        captured.clear();del base,aux
    torch.cuda.reset_peak_memory_stats()
    gradient_trace=json.loads((out/"gradient_trace.json").read_text()) if args.resume and (out/"gradient_trace.json").exists() else []
    for epoch in range(start_epoch,args.epochs):
        tick=time.monotonic();model.train()
        if head:head.train()
        sums={};counts=0;trace=hashlib.sha256();valid_total=0;empty=0;iou_total=0.
        for step,(batch,meta) in enumerate(loader("train",epoch,True)):
            for key in ("row","frame_rows","crop_ids","crop_offsets"):trace.update(meta[key].numpy().tobytes())
            optimizer.zero_grad(set_to_none=True)
            base,aux,terms,aux_terms,n=run(batch,meta,training=True,seed=stable_seed(7,epoch,step,"train-flow-dropout"))
            loss=base if head is None else base+weight*aux
            if not torch.isfinite(loss):raise ValueError("Nonfinite Q loss")
            update=epoch*args.steps+step
            if head and args.gradient_every and (update<4 or (update+1)%args.gradient_every==0):
                from lewam.rich_supervision.gradient_diagnostics import gradient_comparison
                observation=gradient_comparison(base,aux,model.encoder.named_parameters(),weight)
                gradient_trace.append({"updates_completed":update,"epoch":epoch+1,"batch":step,
                    "valid_boxes":aux_terms["valid_boxes"],"base_loss":float(base.detach()),
                    "auxiliary_loss":float(aux.detach()),"auxiliary_weight":weight,
                    "learning_rates":[float(g["lr"]) for g in optimizer.param_groups],
                    "measurement":"raw_loss_gradients_before_clipping_not_Adam_updates",**observation})
                atomic_json(out/"gradient_trace.json",gradient_trace)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if head:torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
            optimizer.step();counts+=n
            for key,value in {**terms,"aux":float(aux.detach()),"box":float(aux_terms["box"].detach()),"iou":float(aux_terms["iou"])}.items():
                sums[key]=sums.get(key,0.)+value*n
            valid_total+=aux_terms["valid_boxes"];empty+=int(aux_terms["valid_boxes"]==0)
            iou_total+=float(aux_terms["iou"])*aux_terms["valid_boxes"]
        model.eval()
        if head:head.eval()
        val_sums={};val_count=0;val_trace=hashlib.sha256();val_boxes=0;val_iou_total=0.
        with torch.no_grad():
            for step,(batch,meta) in enumerate(loader("validation",0,False)):
                for key in ("row","frame_rows","crop_ids","crop_offsets"):val_trace.update(meta[key].numpy().tobytes())
                base,aux,terms,aux_terms,n=run(batch,meta,training=False,seed=stable_seed(7,0,step,"validation-flow"))
                val_count+=n;val_boxes+=aux_terms["valid_boxes"]
                val_iou_total+=float(aux_terms["iou"])*aux_terms["valid_boxes"]
                for key,value in {**terms,"aux":float(aux),"iou":float(aux_terms["iou"])}.items():val_sums[key]=val_sums.get(key,0)+value*n
        row={"epoch":epoch+1,"train":{k:v/counts for k,v in sums.items()},"validation":{k:v/val_count for k,v in val_sums.items()},
            "train_examples":counts,"validation_examples":val_count,"valid_training_boxes":valid_total,"empty_aux_batches":empty,
            "validation_boxes":val_boxes,"data_crop_trace_sha256":trace.hexdigest(),"validation_trace_sha256":val_trace.hexdigest(),
            "elapsed_seconds":time.monotonic()-tick}
        if args.gradient_every or args.head_lr is not None:row["learning_rates"]=[float(g["lr"]) for g in optimizer.param_groups]
        row["train"]["iou"]=iou_total/max(1,valid_total)
        row["validation"]["iou"]=val_iou_total/max(1,val_boxes)
        if not all(np.isfinite(v) for v in row["train"].values()) or not all(np.isfinite(v) for v in row["validation"].values()):
            raise ValueError("Nonfinite Q metrics")
        if epoch>=4 and row["validation"].get("zstd",1)<.005:raise ValueError("Native latent collapse floor triggered")
        history.append(row);scheduler.step()
        improved=row["validation"]["act"]<best
        best=min(best,row["validation"]["act"])
        if improved:
            atomic_torch_save(model.state_dict(),checkpoint/"lewam_best.pt")
            if head:atomic_torch_save(head.state_dict(),checkpoint/"grounding_best.pt")
        atomic_torch_save(model.state_dict(),checkpoint/"lewam_latest.pt")
        atomic_torch_save({"schema_version":1,"model":model.state_dict(),"head":head.state_dict() if head else None,
            "optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"epoch":epoch,
            "best_validation_action_loss":best,"rng":rng_state(),"config_sha256":config_hash,"history":history},checkpoint/"q_full.pt")
        atomic_json(out/"history.json",history)
        print(json.dumps(row),flush=True)
    if hook:hook.remove()
    # Strict native reload proves that policy execution requires no annotation/head.
    from lewam.eval.loaders import load_lewam
    reloaded,_=load_lewam(args.run_name)
    if not all(torch.isfinite(p).all() for p in reloaded.parameters()):raise ValueError("Nonfinite policy checkpoint")
    result={"status":"passed","synthetic":False,"arm":args.arm,"initial_shared_state_sha256":initial_hash,
        "best_validation_action_loss":best,"epochs":len(history),"optimizer_updates":sum(r["train_examples"]//64 for r in history),
        "checkpoint_sha256":file_sha256(checkpoint/"lewam_best.pt"),"strict_policy_reload":"passed",
        "native_policy_has_auxiliary_inputs":False,"history":history,"config_sha256":config_hash,
        "training_peak_allocated_gpu_bytes":torch.cuda.max_memory_allocated(),
        "training_peak_reserved_gpu_bytes":torch.cuda.max_memory_reserved(),"host_memory_peak":"unavailable"}
    atomic_json(out/"outcome.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
