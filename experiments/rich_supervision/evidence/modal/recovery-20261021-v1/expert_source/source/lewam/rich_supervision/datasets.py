"""Q wrapper: preserve native trajectory construction, expose deterministic crops."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .splits import validate_split
from .transforms import crop_choice,transform_box


def load_oracle_labels(path: Path, split: dict) -> dict:
    validate_split(split)
    index={}
    inventory={e["episode_id"]:e for e in split["episodes"]}
    for line in Path(path).read_text().splitlines():
        row=json.loads(line)
        episode=inventory.get(row["episode_id"])
        if episode is None or row["partition"] not in {"train","validation"}:
            raise ValueError("Oracle labels must not expose test frames to pilot training")
        if row["episode_id"] not in split["partitions"][row["partition"]]:
            raise ValueError("Label split differs from frame identity")
        expected=episode["offset"]+row["frame_index_episode"]
        if (row["dataset_sha256"]!=split["dataset_sha256"] or row["camera_view"]!="pixels"
                or row["frame_index_global"]!=expected or not 0<=row["frame_index_episode"]<episode["length"]):
            raise ValueError("Annotation identity mismatch")
        if row["producer"]!="mujoco_visible_geometry_oracle" or row["review_status"]!="simulator_validated_not_human_gold":
            raise ValueError("Do not mix oracle geometry and human/pseudo labels")
        if expected in index:raise ValueError("Duplicate annotated frame")
        if row["bbox_xyxy"] is not None:transform_box(row["bbox_xyxy"],0,0,crop=224)
        index[expected]=row
    return index


class QTrajectoryDataset(Dataset):
    def __init__(self,native,bank,*,seed:int,epoch:int,training:bool,labels:dict|None=None):
        self.native,self.bank=native,bank
        self.seed,self.epoch,self.training=seed,epoch,training
        self.labels=labels

    def __len__(self):return len(self.native)

    def __getitem__(self,index):
        batch=list(self.native[index])
        start=int(self.native.possible_starts[index])
        row=int(self.native.frame_starts[start]);first=int(self.native.ep_starts[start])
        terminal=row+int(self.native.frames_to_terminal[start])
        history=[max(first,row-k*self.native.history_stride) for k in range(self.native.history_len-1,-1,-1)]
        future=[min(terminal,row+(i+1)*self.native.frameskip) for i in range(self.native.num_states)]
        rows=history+future
        crop_ids=[crop_choice(self.seed,self.epoch,row,slot,training=self.training) for slot in range(len(rows))]
        offsets=[self.bank[r,c] for r,c in zip(rows,crop_ids)]
        cropped=[]
        for frame,(top,left) in zip(list(batch[0])+list(batch[4]),offsets):
            top,left=int(top),int(left)
            cropped.append(frame[...,top:top+202,left:left+202].contiguous())
        batch[0]=torch.stack(cropped[:len(history)]);batch[4]=torch.stack(cropped[len(history):])
        box=torch.zeros(4);box_mask=False;presence_known=False
        if self.labels is not None and row in self.labels:
            label=self.labels[row]
            source=self.native.frames[row].permute(1,2,0).contiguous().numpy()
            if hashlib.sha256(source.tobytes()).hexdigest()!=label["image_sha256"]:
                raise ValueError("Label image hash differs from the actual source frame")
            if label["bbox_xyxy"] is not None:
                top,left=offsets[len(history)-1]
                target=transform_box(label["bbox_xyxy"],int(top),int(left))
                box=torch.tensor(target["box"],dtype=torch.float32)
                box_mask=target["box_valid"];presence_known=target["presence_known"]
        return tuple(batch),{"row":row,"frame_rows":torch.tensor(rows),"crop_ids":torch.tensor(crop_ids),
            "crop_offsets":torch.tensor(np.asarray(offsets).copy(),dtype=torch.int64),"box":box,
            "box_mask":torch.tensor(box_mask),"presence_known":torch.tensor(presence_known)}
