"""Inference-only, phase-spaced gallery; frozen selection before joint outcomes."""
import argparse
import importlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.finetuning import SOURCE_POLICY,SOURCE_SHA256


def main():
    import hashlib
    import numpy as np
    import torch
    from hydra import compose,initialize_config_dir
    from lewam.train.datasets import H5Frames
    from lewam.rich_supervision.datasets import load_oracle_labels
    from lewam.rich_supervision.transforms import transform_box
    from lewam.rich_supervision.heads import GroundingHead
    torch.set_num_threads(4)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--run-id",required=True);args=p.parse_args()
    from lewam.rich_supervision.remote_runtime import validate_run_id
    validate_run_id(args.run_id)
    stage=args.storage/"results/rich_supervision/modal"/args.run_id/"grounding_diagnostics"
    summary=json.loads((stage/"summary.json").read_text())
    if summary["status"]!="passed":raise ValueError("Complete the diagnostic run first")
    q=args.storage/"q/q-prepare-20261019-v4";split=json.loads((q/"split.json").read_text())
    if file_sha256(q/"oracle_labels.jsonl")!=summary["oracle_labels_sha256"]:raise ValueError("Labels differ")
    labels=load_oracle_labels(q/"oracle_labels.jsonl",split)
    by_episode={}
    for row,r in sorted(labels.items()):
        if r["partition"]=="validation" and r["bbox_xyxy"] is not None and transform_box(r["bbox_xyxy"],11,11)["box_valid"]:
            by_episode.setdefault(r["episode_id"],[]).append(r)
    selected=[]
    for episode,rows in list(by_episode.items())[:2]:
        selected.extend(rows[i] for i in np.linspace(0,len(rows)-1,5).round().astype(int))
    if len(selected)!=10 or len({r["frame_index_global"] for r in selected})!=10:raise ValueError("Phase-gallery selection differs")
    frames=H5Frames(str(args.storage/"datasets/toolhang.h5"),"pixels");images=[];records=[]
    for r in selected:
        frame=frames[r["frame_index_global"]]
        if hashlib.sha256(frame.permute(1,2,0).contiguous().numpy().tobytes()).hexdigest()!=r["image_sha256"]:
            raise ValueError("Gallery image differs from annotated source")
        images.append(frame[:,11:213,11:213])
        records.append({"row":r["frame_index_global"],"episode_id":r["episode_id"],
            "frame_index_episode":r["frame_index_episode"],"target":transform_box(r["bbox_xyxy"],11,11)["box"],
            "image_sha256":r["image_sha256"],"partition":"validation"})
    native=importlib.import_module("scripts.train_lewam")
    with initialize_config_dir(version_base="1.3",config_dir=str(ROOT/"configs/train")):
        cfg=compose(config_name="tc",overrides=["seed=7",f"dataset_path={args.storage/'datasets/toolhang.h5'}","run_name=phase_gallery"])
    model=native.build_model(native.model_config(cfg,7));model.encoder.crop_size=None;model.eval()
    images=torch.stack(images);pixels=(images.float()/255-native._IMG_MEAN)/native._IMG_STD
    source=args.storage/"checkpoints"/SOURCE_POLICY
    if file_sha256(source/"lewam_best.pt")!=SOURCE_SHA256:raise ValueError("Source weights differ")
    model.load_state_dict(torch.load(source/"lewam_best.pt",map_location="cpu",weights_only=True),strict=True)
    artifacts=json.loads((stage/"persistent_artifacts.json").read_text());predictions={};hashes={}
    with torch.no_grad():
        features=model.encode(pixels)
        for key in ("frozen_probe_lr1e-05","frozen_probe_lr0.001"):
            path=stage/(key+".pt");hashes[str(path)]=file_sha256(path)
            if hashes[str(path)]!=artifacts[path.name]["sha256"]:raise ValueError("Probe head differs")
            head=GroundingHead();head.load_state_dict(torch.load(path,map_location="cpu",weights_only=True));head.eval()
            predictions[key]=head(features)[0].tolist()
        for fit in summary["joint"]:
            if fit["name"]=="ordinary":continue
            path=Path(fit["checkpoint_dir"])/"q_full.pt";hashes[str(path)]=file_sha256(path)
            manifest=json.loads((stage/"joint"/fit["name"]/"checkpoint_manifest.json").read_text())
            if hashes[str(path)]!=manifest[path.name]["sha256"]:raise ValueError("Joint final state differs")
            full=torch.load(path,map_location="cpu",weights_only=False)
            model.load_state_dict(full["model"],strict=True);head=GroundingHead();head.load_state_dict(full["head"],strict=True);head.eval()
            predictions["joint_"+fit["name"]]=head(model.encode(pixels))[0].tolist();del full
    args.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output/"phase_images.npz",images=images.permute(0,2,3,1).numpy())
    atomic_json(args.output/"phase_predictions.json",{"records":records,"predictions":predictions})
    atomic_json(args.output/"summary.json",{"status":"passed","device":"cpu","inference_only":True,
        "new_fits":0,"robot_rollouts":0,"test_evaluated":False,"frames":10,"pretraining_evaluation_overlap":True,
        "selection":"First two validation episodes by frame order; five uniformly spaced retained labels per episode, no prediction-based selection",
        "script_sha256":file_sha256(Path(__file__)),"input_checkpoint_hashes":hashes,
        "output_hashes":{p.name:file_sha256(p) for p in args.output.iterdir() if p.is_file()}})


if __name__=="__main__":main()
