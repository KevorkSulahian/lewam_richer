"""Blind unchanged/injected-change controls; injection is not task-failure proof."""
from __future__ import annotations

import copy
import random
import torch
from pathlib import Path
from .checkpoints import load_state_dict,sha256_file
from .wsp_io import atomic_json


def blind_plan(identities, seed):
    """Public records contain neither source identity, fault label nor private paths."""
    private=[]
    for identity in identities:
        for variant in ("unchanged", "bias_shift", "head_suppression"):
            private.append(dict(identity=identity, variant=variant,
                behavioral_fault_qualified=False,
                qualification="unmeasured; injected change is not automatically a failure"))
    random.Random(seed).shuffle(private)
    public=[];key={}
    for index,row in enumerate(private):
        label=f"network_{index:03d}"
        public.append(dict(label=label, task="audit for an introduced change; abstention allowed"))
        key[label]=row
    return public,key


def inject_state(state, specification):
    """Return an independent copy and exact change mask; never mutate the source."""
    result={n:t.clone() for n,t in state.items()}
    variant=specification["variant"]
    if variant == "unchanged":
        pass
    elif variant == "bias_shift":
        name=specification["parameter"]
        index=tuple(specification["index"])
        amount=float(specification["amount"])
        if not torch.isfinite(torch.tensor(amount)):
            raise ValueError("finite injection required")
        result[name][index] += amount
    elif variant == "head_suppression":
        name=specification["parameter"]
        start,stop=specification["input_columns"]
        if result[name].ndim != 2 or not 0 <= start < stop <= result[name].shape[1]:
            raise ValueError("valid input-column interval required")
        result[name][:,start:stop]=0
    else:
        raise ValueError("unknown controlled injection")
    for name,value in result.items():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError("non-finite injected state")
    masks={n:(t != state[n]) for n,t in result.items() if not torch.equal(t,state[n])}
    return result,masks


def localization_score(proposed, injected):
    """Coordinate overlap, separate from behavioral repair and natural-failure claims."""
    tp=fp=fn=0
    for name in proposed.keys() | injected.keys():
        a=proposed.get(name);b=injected.get(name)
        shape=a.shape if a is not None else b.shape
        if a is not None and b is not None and a.shape != b.shape:
            raise ValueError("localization mask shape mismatch")
        a=torch.zeros(shape,dtype=torch.bool) if a is None else a.cpu().bool()
        b=torch.zeros(shape,dtype=torch.bool) if b is None else b.cpu().bool()
        tp+=int((a & b).sum());fp+=int((a & ~b).sum());fn+=int((~a & b).sum())
    return dict(true_positive_coordinates=tp,extra_coordinates=fp,missed_coordinates=fn,
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None)


def materialize_blind_copies(profiles,key,specifications,output,*,execution_enabled=False):
    """Future controlled-copy creation, gated separately from setup preparation."""
    if execution_enabled is not True:
        raise PermissionError("real controlled copies disabled during setup")
    output=Path(output);output.mkdir(parents=True,exist_ok=False,mode=0o700)
    receipts={}
    by_identity={p["identity"]:p for p in profiles.values()}
    for label,row in key.items():
        profile=by_identity[row["identity"]]
        source=Path(profile["checkpoint"])
        if sha256_file(source)!=profile["checkpoint_sha256"]:
            raise ValueError("control source changed")
        spec=dict(variant=row["variant"])
        if row["variant"]!="unchanged":
            spec.update(specifications[row["variant"]])
        state=load_state_dict(source)
        candidate,masks=inject_state(state,spec)
        destination=output/f"{label}.pt"
        torch.save(candidate,destination)
        receipts[label]=dict(checkpoint=str(destination),checkpoint_sha256=sha256_file(destination),
            source_sha256=profile["checkpoint_sha256"],private_specification=spec,
            changed_entries=sum(int(m.sum()) for m in masks.values()),behavioral_fault_qualified=False)
    atomic_json(output/"private_injection_receipts.json",receipts)
    return receipts
