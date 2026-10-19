"""Bounded pretrained grounding diagnostics; no simulator success evaluation."""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now,verify_source_snapshot
from lewam.rich_supervision.finetuning import SOURCE_POLICY,SOURCE_SHA256
from lewam.rich_supervision.remote_runtime import run_logged,validate_run_id


def main():
    import numpy as np
    import torch
    from hydra import initialize_config_dir,compose
    from lewam.train.datasets import load_frames
    from lewam.rich_supervision.datasets import load_oracle_labels
    from lewam.rich_supervision.transforms import transform_box
    from lewam.rich_supervision.splits import validate_split
    from lewam.rich_supervision.heads import GroundingHead,grounding_loss
    from lewam.rich_supervision.reproducibility import rng_scope,state_hash,atomic_torch_save
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage",type=Path,required=True)
    p.add_argument("--q-artifacts",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--run-id",required=True)
    args=p.parse_args();validate_run_id(args.run_id)
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    if not torch.cuda.is_available():raise RuntimeError("Use the bounded Modal GPU worker")
    device="cuda";q=args.q_artifacts;source=args.storage/"checkpoints"/SOURCE_POLICY
    started=time.monotonic()
    verified=verify_source_snapshot(ROOT,ROOT/"experiments/rich_supervision/evidence/phase0/upstream_snapshot.json")
    atomic_json(out/"native_source_verification.json",verified)
    if verified["status"]!="passed":raise ValueError("Protected native source differs")
    atomic_json(out/"executed_source_hashes.json",{str(p.relative_to(ROOT)):file_sha256(p) for p in
        [*sorted((ROOT/"lewam/rich_supervision").glob("*.py")),ROOT/"scripts/rich/diagnose_grounding.py",ROOT/"scripts/rich/train_q.py"]})
    source_hash=file_sha256(source/"lewam_best.pt")
    if source_hash!=SOURCE_SHA256:raise ValueError("Source checkpoint differs")
    split=json.loads((q/"split.json").read_text());validate_split(split)
    manifest=json.loads((q/"manifest.json").read_text())
    for name in ("split.json","oracle_labels.jsonl","crop_bank.npy"):
        if file_sha256(q/name)!=manifest["files"][name]["sha256"]:raise ValueError("Q artifact changed")
    dataset_hash=file_sha256(args.storage/"datasets/toolhang.h5")
    if dataset_hash!=split["dataset_sha256"]:raise ValueError("Source dataset differs")
    decoded=args.storage/"decomp/toolhang/pixels.npy"
    fingerprint=json.loads(decoded.with_name("source_fingerprint.json").read_text())
    if file_sha256(decoded)!=fingerprint["decoded_sha256"]:raise ValueError("Decoded pixels differ")
    frames=load_frames(str(args.storage/"datasets/toolhang.h5"),["pixels"],"decomp",str(args.storage/"decomp"),False)
    labels=load_oracle_labels(q/"oracle_labels.jsonl",split)
    native=importlib.import_module("scripts.train_lewam")
    with initialize_config_dir(version_base="1.3",config_dir=str(ROOT/"configs/train")):
        cfg=compose(config_name="tc",overrides=["seed=7",f"dataset_path={args.storage/'datasets/toolhang.h5'}","run_name=grounding_diagnostic"])
    with rng_scope(7,device):model=native.build_model(native.model_config(cfg,7)).to(device)
    state=torch.load(source/"lewam_best.pt",map_location=device,weights_only=True)
    model.load_state_dict(state,strict=True);source_state_hash=state_hash(state);del state
    model.encoder.crop_size=None;model.eval()
    cache={};preview_images=[];preview_rows=[]
    for partition in ("train","validation"):
        records=[];images=[];features=[];boxes=[];seen=set();preview_indices=[]
        for row,label in sorted(labels.items()):
            if label["partition"]!=partition or label["bbox_xyxy"] is None:continue
            target=transform_box(label["bbox_xyxy"],11,11)
            if not target["box_valid"]:continue
            frame=frames[row]
            digest=hashlib.sha256(frame.permute(1,2,0).contiguous().numpy().tobytes()).hexdigest()
            if digest!=label["image_sha256"]:raise ValueError("Actual labeled RGB differs")
            image=frame[:,11:213,11:213].contiguous()
            index=len(records)
            record={"row":row,"episode_id":label["episode_id"],"partition":partition,
                "image_sha256":digest,"target":target["box"],"crop_tl":[11,11]}
            if label["episode_id"] not in seen and len(preview_indices)<8:
                preview_indices.append(index);preview_images.append(image.permute(1,2,0).numpy())
                preview_rows.append(record)
                seen.add(label["episode_id"])
            records.append(record);images.append(image);boxes.append(target["box"])
            if len(images)==64:
                with torch.no_grad():features.append(model.encode((torch.stack(images).to(device).float()/255-native._IMG_MEAN.to(device))/native._IMG_STD.to(device)).detach())
                images=[]
        if images:
            with torch.no_grad():features.append(model.encode((torch.stack(images).to(device).float()/255-native._IMG_MEAN.to(device))/native._IMG_STD.to(device)).detach())
        if len(preview_indices)!=8:raise ValueError("Need eight distinct-episode previews per partition")
        cache[partition]={"features":torch.cat(features),"boxes":torch.tensor(boxes,device=device),
            "records":records,"preview_indices":preview_indices}
    np.savez_compressed(out/"preview_images.npz",images=np.stack(preview_images))
    atomic_json(out/"preview_rows.json",preview_rows)
    atomic_torch_save({k:{"features":v["features"].cpu(),"boxes":v["boxes"].cpu(),"records":v["records"]} for k,v in cache.items()},out/"frozen_features.pt")
    feature_source_unchanged=state_hash(model.state_dict())==source_state_hash
    if not feature_source_unchanged:raise ValueError("Frozen extraction mutated model buffers or weights")
    del model
    def loss_terms(head,features,boxes):
        predicted,logits=head(features)
        yes=torch.ones(len(boxes),dtype=torch.bool,device=device)
        loss,terms=grounding_loss(predicted,logits,boxes,yes,yes)
        return loss,terms,predicted
    def measure(head,data):
        head.eval()
        with torch.no_grad():
            loss,terms,predicted=loss_terms(head,data["features"],data["boxes"])
        return {"loss":float(loss),"iou":float(terms["iou"]),"examples":len(data["boxes"])},predicted
    snapshots={};fits=[]
    small_indices=cache["train"]["preview_indices"]
    small={"features":cache["train"]["features"][small_indices],"boxes":cache["train"]["boxes"][small_indices]}
    audit_steps={0,1,2,4,8,16,32,64,128,256,512,768,1024}
    for experiment,rates in (("eight_frame_memorization",(1e-5,1e-3)),("frozen_probe",(1e-5,1e-4,1e-3))):
        data=small if experiment=="eight_frame_memorization" else cache["train"]
        for lr in rates:
            key=f"{experiment}_lr{lr:g}"
            with rng_scope(9007,device):head=GroundingHead().to(device)
            initial_head_hash=state_hash(head.state_dict())
            optimizer=torch.optim.AdamW(head.parameters(),lr=lr,weight_decay=float(cfg.train.weight_decay))
            rng=np.random.default_rng(20261020);history=[]
            for step in range(1025):
                if step in audit_steps:
                    train_metrics,_=measure(head,data);val_metrics,_=measure(head,cache["validation"])
                    history.append({"updates":step,"train":train_metrics,"validation":val_metrics})
                if step==1024:break
                indices=np.arange(8) if experiment=="eight_frame_memorization" else rng.integers(0,len(data["features"]),64)
                head.train();optimizer.zero_grad(set_to_none=True)
                loss,_,_=loss_terms(head,data["features"][indices],data["boxes"][indices])
                if not torch.isfinite(loss):raise ValueError("Nonfinite head loss")
                loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.);optimizer.step()
            predictions=[]
            for partition in ("train","validation"):
                metrics,predicted=measure(head,cache[partition])
                for i in cache[partition]["preview_indices"]:
                    predictions.append(predicted[i].cpu().tolist())
            snapshots[key]=predictions
            fit={"experiment":experiment,"head_lr":lr,"steps":1024,"policy_updated":False,
                "head_initial_sha256":initial_head_hash,"history":history}
            fits.append(fit);atomic_json(out/"frozen_fits.json",fits)
            atomic_torch_save(head.state_dict(),out/f"{key}.pt")
            print(json.dumps({"phase":key,"initial":history[0],"final":history[-1]}),flush=True)
            del head,optimizer
    # Retain no policy graphs/weights during the native joint-training subprocesses.
    del cache
    torch.cuda.empty_cache()
    joint=[];prior=None
    for name,arm,head_lr in (("ordinary","A",None),("same_rate","B-oracle",1e-5),("separate_rate","B-oracle",1e-3)):
        stage=out/"joint"/name;stage.mkdir(parents=True)
        policy=f"diag_{name}_{args.run_id}"
        command=[sys.executable,"scripts/rich/train_q.py","--storage",str(args.storage),"--q-artifacts",str(q),
            "--output",str(stage),"--run-name",policy,"--arm",arm,"--epochs","5","--steps","256",
            "--init-policy",SOURCE_POLICY,"--gradient-every","128"]
        if head_lr is not None:command += ["--head-lr",str(head_lr)]
        timing=run_logged(command,root=ROOT,output=stage,name="training",timeout=900)
        if timing["status"]!="passed":raise RuntimeError(f"Joint diagnostic failed: {name}")
        result=json.loads((stage/"outcome.json").read_text())
        if result["optimizer_updates"]!=1280 or result["initial_shared_state_sha256"]!=source_state_hash:
            raise ValueError("Unexpected joint initialization/budget")
        traces=[(r["data_crop_trace_sha256"],r["validation_trace_sha256"]) for r in result["history"]]
        if prior is not None and prior!=traces:raise ValueError("Joint diagnostic sample/crop schedules differ")
        prior=traces
        checkpoint=args.storage/"checkpoints"/policy
        model=native.build_model(native.model_config(cfg,7)).to(device)
        full=torch.load(checkpoint/"q_full.pt",map_location=device,weights_only=False)
        model.load_state_dict(full["model"],strict=True);model.encoder.crop_size=None;model.eval()
        val_records=[r for r in labels.values() if r["partition"]=="validation" and r["bbox_xyxy"] is not None and transform_box(r["bbox_xyxy"],11,11)["box_valid"]]
        full_val=None
        if full["head"] is not None:
            head=GroundingHead().to(device);head.load_state_dict(full["head"],strict=True);head.eval()
            iou_sum=0;count=0
            with torch.no_grad():
                for start in range(0,len(val_records),64):
                    rows=val_records[start:start+64]
                    images=torch.stack([frames[r["frame_index_global"]][:,11:213,11:213] for r in rows]).to(device)
                    target=torch.tensor([transform_box(r["bbox_xyxy"],11,11)["box"] for r in rows],device=device)
                    _,terms,_=loss_terms(head,model.encode((images.float()/255-native._IMG_MEAN.to(device))/native._IMG_STD.to(device)),target)
                    count+=len(rows);iou_sum+=float(terms["iou"])*len(rows)
                preview=torch.from_numpy(np.stack(preview_images)).permute(0,3,1,2).to(device)
                prediction,_=head(model.encode((preview.float()/255-native._IMG_MEAN.to(device))/native._IMG_STD.to(device)))
                snapshots[f"joint_{name}"]=prediction.cpu().tolist()
            full_val={"iou":iou_sum/count,"examples":count,"epoch":5,"checkpoint":"fixed_final"}
            del head
        artifact_hashes={path.name:{"sha256":file_sha256(path),"bytes":path.stat().st_size} for path in checkpoint.glob("*.pt")}
        atomic_json(stage/"checkpoint_manifest.json",artifact_hashes)
        joint.append({"name":name,"policy":policy,"head_lr":head_lr,"updates":1280,"final":result["history"][-1],
            "initial_validation":json.loads((stage/"initial_validation.json").read_text()),
            "full_labeled_validation":full_val,"checkpoint_dir":str(checkpoint),"success_evaluation":"not_run"})
        atomic_json(out/"joint_summary.json",joint)
        del model,full
        torch.cuda.empty_cache()
    atomic_json(out/"box_predictions.json",snapshots)
    unchanged=file_sha256(source/"lewam_best.pt")==SOURCE_SHA256
    if not unchanged:raise ValueError("Source checkpoint mutated")
    summary={"status":"passed","synthetic":False,"created_at":utc_now(),"run_id":args.run_id,
        "source_policy":SOURCE_POLICY,"source_checkpoint_sha256":SOURCE_SHA256,"source_state_sha256":source_state_hash,
        "source_dataset_sha256":dataset_hash,"split_sha256":split["sha256"],
        "oracle_labels_sha256":file_sha256(q/"oracle_labels.jsonl"),"source_config_sha256":file_sha256(source/"lewam_config.json"),
        "frozen_extraction_source_unchanged":feature_source_unchanged,"original_checkpoint_unchanged":unchanged,
        "fit_partitions":["train"],"evaluation_partition":"validation","pretraining_evaluation_overlap":True,
        "test_evaluated":False,"robot_success_evaluated":False,"matched_joint_sample_crop_traces":True,
        "frozen_fits":fits,"joint":joint,"elapsed_seconds":time.monotonic()-started,
        "limits":"Diagnostic learning tests only; frozen probes use dense labeled sampling and center crops; joint runs retain uniform sparse sampling and native five-epoch cosine schedule. No unseen-data or task-success claim."}
    atomic_json(out/"summary.json",summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in {"frozen_fits","joint"}},indent=2),flush=True)


if __name__=="__main__":main()
