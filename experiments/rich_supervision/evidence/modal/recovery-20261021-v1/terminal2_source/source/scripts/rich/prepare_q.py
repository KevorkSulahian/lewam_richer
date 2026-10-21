"""Freeze Q splits/statistics/crops and validate simulator-only tool targets.

Does not create human labels. Test frames are fingerprinted for leakage and
initialization provenance, never exported to the pilot annotation cache.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.splits import grouped_split, train_action_statistics, evaluation_manifest
from lewam.rich_supervision.transforms import frame_crop_bank

DATA_HASH = "98a2578938aae6175a1ab1d28ce308bee45ecda1d662f4109998dfe6e04fca0b"


def array_hash(array):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main():
    import h5py
    import hdf5plugin  # noqa
    import numpy as np
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage",type=Path,required=True)
    parser.add_argument("--run-id",required=True)
    args=parser.parse_args()
    storage=args.storage
    output=storage/"results/rich_supervision/modal"/args.run_id/"q_prepare"
    artifacts=storage/"q"/args.run_id
    artifacts.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    h5path=storage/"datasets/toolhang.h5"
    if file_sha256(h5path)!=DATA_HASH:raise ValueError("Wrong benchmark bytes")
    frames=np.load(storage/"decomp/toolhang/pixels.npy",mmap_mode="r")
    inventory=[]
    with h5py.File(h5path,"r") as h:
        offsets=np.asarray(h["ep_offset"][:]).reshape(-1)
        lengths=np.asarray(h["ep_len"][:]).reshape(-1)
        starts,indices=np.unique(offsets,return_index=True)
        lens=lengths[indices]
        actions=np.asarray(h["action"][:])
        for i,(start,length) in enumerate(zip(starts,lens)):
            start,length=int(start),int(length)
            state=np.asarray(h["state"][start])
            trajectory=hashlib.sha256(np.ascontiguousarray(h["state"][start:start+length]).tobytes())
            trajectory.update(np.ascontiguousarray(actions[start:start+length]).tobytes())
            rgb=np.ascontiguousarray(frames[start].transpose(1,2,0))
            source=np.asarray(h["pixels"][start])
            if source.shape==(3,224,224):source=source.transpose(1,2,0)
            if not np.array_equal(rgb,source):raise ValueError("Decoded/source RGB mismatch")
            inventory.append({"episode_id":f"episode_{i:05d}","ep_idx":int(h["ep_idx"][start]),
                "offset":start,"length":length,"initial_state_sha256":array_hash(state),
                "initial_rgb_sha256":array_hash(rgb),"trajectory_sha256":trajectory.hexdigest(),
                "model_xml_sha256":array_hash(np.asarray(h["model_xml"][i])) if "model_xml" in h else None})
    split=grouped_split(inventory,DATA_HASH)
    stats=train_action_statistics(actions,split)
    atomic_json(artifacts/"split.json",split)
    atomic_json(artifacts/"action_statistics.json",stats)
    atomic_json(artifacts/"pilot_validation.json",evaluation_manifest(split,"validation",count=20,seed=70007))
    atomic_json(artifacts/"sealed_test_initializations.json",evaluation_manifest(split,"test",count=50,seed=10007))
    bank=np.zeros((len(frames),4,2),dtype=np.uint8)
    for episode in inventory:
        for step in range(episode["length"]):
            bank[episode["offset"]+step]=frame_crop_bank(DATA_HASH,episode["episode_id"],step)
    np.save(artifacts/"crop_bank.npy",bank)
    atomic_json(artifacts/"crop_manifest.json",{"schema_version":1,"split_sha256":split["sha256"],
        "source_sha256":DATA_HASH,"frames":len(frames),"k":4,"crop_size":202,"image_size":224,
        "coordinate_order":"top,left","sha256":file_sha256(artifacts/"crop_bank.npy"),"version":"q-crops-v1"})
    for name in ["split.json","action_statistics.json","pilot_validation.json","sealed_test_initializations.json","crop_manifest.json"]:
        (output/name).write_bytes((artifacts/name).read_bytes())
    atomic_json(output/"progress.json",{"phase":"oracle_alignment","updated_at":utc_now(),"split_sha256":split["sha256"]})

    # Software rendering makes this preparation independent of the occupied GPU.
    import mujoco
    from lewam.envs.robomimic_gc_env import RoboMimicGCEnv
    env=RoboMimicGCEnv(str(ROOT/"assets/robomimic_toolhang_env_meta.json"))
    env.reset()
    model=mujoco.MjModel.from_xml_string(env._model_xml)
    data=mujoco.MjData(model)
    renderer=mujoco.Renderer(model,height=224,width=224)
    options=mujoco.MjvOption()
    options.geomgroup[0]=0  # robosuite render_collision_mesh=False; visual meshes are group 1.
    options.sitegroup[:]=0  # diagnostic end-effector sites are not dataset RGB observations.
    joint=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,"tool_joint0")
    if joint<0:raise ValueError("Tool joint mapping is unavailable")
    root=int(model.jnt_bodyid[joint])
    def under_tool(body):
        while body>0:
            if body==root:return True
            body=int(model.body_parentid[body])
        return False
    geoms=[g for g in range(model.ngeom) if under_tool(int(model.geom_bodyid[g]))]
    if not geoms:raise ValueError("No tool geometries mapped")
    def restore(state):
        flat=np.asarray(state).reshape(-1)
        if len(flat)!=1+model.nq+model.nv:raise ValueError("Recorded MuJoCo state layout differs")
        mujoco.mj_resetData(model,data)
        data.time=flat[0];data.qpos[:]=flat[1:1+model.nq];data.qvel[:]=flat[1+model.nq:]
        mujoco.mj_forward(model,data)
    def render(state,segmentation=False):
        restore(state)
        if segmentation:renderer.enable_segmentation_rendering()
        else:renderer.disable_segmentation_rendering()
        renderer.update_scene(data,camera="agentview",scene_option=options)
        return renderer.render().copy()
    episode_of={e["episode_id"]:e for e in inventory}
    # Fixed thresholds and training-only orientation calibration precede fits.
    diagnostic=[]
    for partition in ("train","validation"):
        for key in split["partitions"][partition][:10]:
            e=episode_of[key]
            for fraction in (0.,.5):
                diagnostic.append((partition,e,e["offset"]+int((e["length"]-6)*fraction)))
    checks=[]
    previews=[]
    with h5py.File(h5path,"r") as h:
        raw=[]
        for partition,e,row in diagnostic:
            rendered=render(h["state"][row])
            source=np.ascontiguousarray(frames[row].transpose(1,2,0))
            raw.append((partition,e,row,source,rendered))
        train_raw=[r for r in raw if r[0]=="train"]
        errors=[np.median([np.abs((r[4][::-1] if flip else r[4]).astype(float)-r[3]).mean() for r in train_raw]) for flip in (False,True)]
        flip=bool(errors[1]<errors[0])
        for partition,e,row,source,rendered in raw:
            rendered=rendered[::-1] if flip else rendered
            mask_image=render(h["state"][row],True)
            mask_image=mask_image[::-1] if flip else mask_image
            mask=np.isin(mask_image[...,0],geoms)&(mask_image[...,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
            error=float(np.abs(rendered.astype(float)-source).mean())
            object_error=float(np.abs(rendered.astype(float)-source)[mask].mean()) if mask.any() else None
            repeated=render(h["state"][row]);repeated=repeated[::-1] if flip else repeated
            if not np.array_equal(repeated,rendered):raise ValueError("State restoration rendering is not repeatable")
            ys,xs=np.nonzero(mask)
            box=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)] if len(xs)>=4 else None
            checks.append({"partition":partition,"episode_id":e["episode_id"],"row":row,
                "source_rgb_sha256":array_hash(source),"restored_rgb_sha256":array_hash(rendered),
                "rgb_mae_255":error,"object_rgb_mae_255":object_error,"tool_visible_pixels":int(mask.sum()),"bbox":box})
            if len(previews)<8:previews.append((source,rendered,box))
        whole=np.asarray([r["rgb_mae_255"] for r in checks])
        object_errors=[r["object_rgb_mae_255"] for r in checks if r["object_rgb_mae_255"] is not None]
        gate=bool(np.mean(whole<25)>=.9 and np.median(whole)<20 and len(object_errors)>=30 and np.median(object_errors)<35)
        alignment={"status":"passed" if gate else "failed","producer":"simulator_geometry_not_human_gold",
            "orientation_calibration_partition":"train","vertical_flip":flip,"train_orientation_mae":list(map(float,errors)),
            "thresholds":{"fraction_rgb_mae_below_25":.9,"median_rgb_mae_below":20,"median_object_mae_below":35,"min_visible_checks":30},
            "median_rgb_mae":float(np.median(whole)),"median_object_rgb_mae":float(np.median(object_errors)) if object_errors else None,
            "repeat_restoration":"pixel_exact","tool_joint":"tool_joint0","tool_geom_ids":geoms,
            "checks":checks,"mujoco":mujoco.__version__}
        atomic_json(output/"oracle_alignment.json",alignment)
        # Render inspectable paired source/restored examples without claiming review.
        from PIL import Image,ImageDraw
        sheet=Image.new("RGB",(448,248*len(previews)),"white")
        draw=ImageDraw.Draw(sheet)
        for i,(source,rendered,box) in enumerate(previews):
            sheet.paste(Image.fromarray(source),(0,248*i+24));sheet.paste(Image.fromarray(rendered),(224,248*i+24))
            draw.text((4,248*i+5),"Dataset RGB + simulator tool box",fill="black")
            draw.text((228,248*i+5),"Restored simulator RGB",fill="black")
            if box:
                draw.rectangle((box[0],248*i+24+box[1],box[2],248*i+24+box[3]),outline="cyan",width=2)
                draw.rectangle((224+box[0],248*i+24+box[1],224+box[2],248*i+24+box[3]),outline="cyan",width=2)
        sheet.save(artifacts/"oracle_alignment.png")
        if not gate:raise ValueError("Simulator alignment gate failed; do not train from unvalidated oracle targets")
        labels=[]
        for partition,n in (("train",20),("validation",10)):
            for key in split["partitions"][partition]:
                episode=episode_of[key]
                for step in np.linspace(0,episode["length"]-6,n,dtype=int):
                    row=episode["offset"]+int(step)
                    seg=render(h["state"][row],True)
                    seg=seg[::-1] if flip else seg
                    mask=np.isin(seg[...,0],geoms)&(seg[...,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
                    ys,xs=np.nonzero(mask)
                    box=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)] if len(xs)>=4 else None
                    labels.append({"schema_version":1,"dataset_sha256":DATA_HASH,"episode_id":key,"partition":partition,
                        "frame_index_episode":int(step),"frame_index_global":row,"camera_view":"pixels",
                        "image_sha256":array_hash(np.ascontiguousarray(frames[row].transpose(1,2,0))),
                        "bbox_xyxy":box,"visible_pixels":int(mask.sum()),"instance_role":"tool",
                        "coordinate_system":"original_pixel_xyxy","presence":"present" if box else "unknown",
                        "producer":"mujoco_visible_geometry_oracle","review_status":"simulator_validated_not_human_gold"})
                atomic_json(output/"progress.json",{"phase":"oracle_labels","episode":key,"labels":len(labels),"updated_at":utc_now()})
    with (artifacts/"oracle_labels.jsonl").open("w") as handle:
        for row in labels:handle.write(json.dumps(row,sort_keys=True)+"\n")
    renderer.close()
    close=getattr(getattr(env.env,"env",None),"close",None)
    if close:close()
    manifest={"schema_version":1,"status":"passed","protocol":"Q-B-oracle","synthetic":False,
        "source_sha256":DATA_HASH,"split_sha256":split["sha256"],"statistics_sha256":stats["sha256"],
        "artifacts":str(artifacts),"label_source":"simulator_geometry_not_human_gold","human_gold_status":"not_reviewed",
        "core_annotated_B_gate":"pending_human_review_separate_from_oracle_pilot",
        "label_counts":{part:sum(r["partition"]==part for r in labels) for part in ("train","validation","test")},
        "visible_labels":sum(r["bbox_xyxy"] is not None for r in labels),"test_labels_generated":False,
        "files":{p.name:{"sha256":file_sha256(p),"bytes":p.stat().st_size} for p in artifacts.iterdir() if p.is_file()},
        "elapsed_seconds":time.monotonic()-started}
    atomic_json(artifacts/"manifest.json",manifest);atomic_json(output/"manifest.json",manifest)
    atomic_json(output/"progress.json",{"status":"completed","phase":"completed","updated_at":utc_now()})
    print(json.dumps(manifest,indent=2))


if __name__=="__main__":main()
