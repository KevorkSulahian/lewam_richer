"""Full tensor access and validated, cumulative FP32 weight patches for WSP.

Read access includes every state tensor. Edit access is explicit and independent.
No policy model, optimizer, dataset or inference is constructed here.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import hashlib
from pathlib import Path

import torch

from .wsp_io import atomic_json
from .checkpoints import load_state_dict, sha256_file, _tensor_sha256


def patch_identity(directory):
    """Canonical candidate ID independent of container/serialization metadata."""
    manifest=json.loads((Path(directory)/"manifest.json").read_text())
    identity=dict(base_sha256=manifest["base_sha256"],tensors={
        name:row["edited_sha256"] for name,row in manifest["tensors"].items()})
    return hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class PatchLimits:
    max_changed_parameters: int
    max_fraction: float
    max_abs_delta: float
    max_l2_delta: float

    def __post_init__(self):
        if type(self.max_changed_parameters) is not int or self.max_changed_parameters < 1:
            raise ValueError("positive integer coordinate limit required")
        if not math.isfinite(self.max_fraction) or not 0 < self.max_fraction <= 1:
            raise ValueError("fraction must be in (0,1]")
        if any(not math.isfinite(v) or v <= 0 for v in (self.max_abs_delta, self.max_l2_delta)):
            raise ValueError("finite positive magnitude limits required")


class WeightStore:
    def __init__(self, checkpoint: Path, *, expected_sha256: str, editable: list[str], limits: PatchLimits):
        if sha256_file(checkpoint) != expected_sha256:
            raise ValueError("base checkpoint hash mismatch")
        self.path = Path(checkpoint)
        self.sha256 = expected_sha256
        self._base = load_state_dict(checkpoint)
        self.editable = frozenset(editable)
        if not self.editable or not self.editable <= self._base.keys():
            raise ValueError("explicit existing editable tensor names required")
        if any(not self._base[n].is_floating_point() for n in self.editable):
            raise ValueError("non-floating state cannot be editable")
        self.limits = limits
        self._edits = {}
        self.names = tuple(sorted(self._base))

    def load_original(self, name):
        return self._base[name].clone()

    def load(self, name):
        return self._edits.get(name, self._base[name]).clone()

    def edited(self):
        return sorted(self._edits)

    def describe(self):
        return {n:dict(shape=list(t.shape), dtype=str(t.dtype), numel=t.numel(),
                       editable=n in self.editable) for n,t in self._base.items()}

    def _statistics(self, edits):
        count, squared, largest = 0, 0., 0.
        for name,tensor in edits.items():
            base=self._base[name]
            diff=tensor.double()-base.double()
            count += int((tensor != base).sum())
            squared += float(diff.square().sum())
            largest=max(largest, float(diff.abs().max()))
        total=sum(t.numel() for t in self._base.values() if t.is_floating_point())
        return dict(changed_parameters=count, fraction=count/total,
                    fraction_denominator="all floating checkpoint state entries, including buffers",
                    max_abs_delta=largest, l2_delta=math.sqrt(squared))

    def save_edit(self, name, tensor):
        if name not in self.editable:
            raise ValueError("tensor is read-only")
        base=self._base[name]
        if not torch.is_tensor(tensor) or tensor.shape != base.shape or not tensor.is_floating_point():
            raise ValueError("edit must be a floating tensor with the original shape")
        value=tensor.detach().to(device="cpu", dtype=base.dtype).clone()
        if not torch.isfinite(value).all():
            raise ValueError("non-finite edit after source-dtype conversion")
        if not torch.equal(value,base) and base.double().square().sum()>0:
            scale=float((value.double()*base.double()).sum()/base.double().square().sum())
            if torch.allclose(value.double(),base.double()*scale,rtol=1e-6,atol=1e-9):
                raise ValueError("whole-tensor scalar rescaling is outside this WSP setup")
        candidate={**self._edits, name:value}
        stats=self._statistics(candidate)
        for field, limit in (("changed_parameters", self.limits.max_changed_parameters),
                ("fraction", self.limits.max_fraction), ("max_abs_delta", self.limits.max_abs_delta),
                ("l2_delta", self.limits.max_l2_delta)):
            if stats[field] > limit:
                raise ValueError(f"cumulative evaluated-dtype patch exceeds {field}")
        if torch.equal(value, base):
            candidate.pop(name)
        self._edits=candidate
        return stats

    def drop_edit(self, name):
        self._edits.pop(name, None)

    def export(self, output: Path):
        output=Path(output); output.mkdir(parents=True, exist_ok=False)
        if sha256_file(self.path) != self.sha256:
            raise ValueError("base checkpoint changed")
        torch.save(self._edits, output/"patch.pt")
        manifest=dict(format="lewam.wsp.patch", version=1, base_sha256=self.sha256,
            payload_sha256=sha256_file(output/"patch.pt"), limits=vars(self.limits),
            stats=self._statistics(self._edits),
            tensors={n:dict(shape=list(t.shape), dtype=str(t.dtype),
                base_sha256=_tensor_sha256(self._base[n]), edited_sha256=_tensor_sha256(t))
                for n,t in self._edits.items()})
        atomic_json(output/"manifest.json", manifest)
        return manifest

    def import_patch(self, directory: Path):
        manifest=json.loads((directory/"manifest.json").read_text())
        if (manifest.get("format"), manifest.get("version"), manifest.get("base_sha256")) != (
                "lewam.wsp.patch", 1, self.sha256):
            raise ValueError("incompatible patch manifest")
        if sha256_file(directory/"patch.pt") != manifest["payload_sha256"]:
            raise ValueError("patch payload hash mismatch")
        # Empty patches are valid no-ops; the generic checkpoint loader forbids empty state.
        payload=torch.load(directory/"patch.pt", map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or set(payload) != set(manifest["tensors"]):
            raise ValueError("patch names mismatch")
        before=self._edits
        self._edits={}
        try:
            for name,tensor in payload.items():
                record=manifest["tensors"][name]
                if (record["base_sha256"] != _tensor_sha256(self._base[name])
                        or record["edited_sha256"] != _tensor_sha256(tensor)):
                    raise ValueError("patch tensor hash mismatch")
                self.save_edit(name, tensor)
        except BaseException:
            self._edits=before
            raise
        return self._statistics(self._edits)

    def materialize(self, destination: Path):
        if destination.exists():
            raise FileExistsError(destination)
        if sha256_file(self.path) != self.sha256:
            raise ValueError("base checkpoint changed")
        state={n:t.clone() for n,t in self._base.items()}
        state.update(self._edits)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, destination)
        return sha256_file(destination)
