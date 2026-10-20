"""Independent RNG scopes, shared-state hashes and epoch-boundary checkpoints."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import random
import numpy as np
import torch


@contextmanager
def rng_scope(seed,device="cpu"):
    devices=[torch.cuda.current_device()] if str(device).startswith("cuda") else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed))
        if devices:torch.cuda.manual_seed_all(int(seed))
        yield


def state_hash(state):
    result=hashlib.sha256()
    for name,value in sorted(state.items()):
        tensor=value.detach().cpu().contiguous()
        result.update(name.encode());result.update(str((tensor.dtype,tuple(tensor.shape))).encode())
        result.update(tensor.numpy().tobytes())
    return result.hexdigest()


def rng_state():
    return {"python":random.getstate(),"numpy":np.random.get_state(),"torch_cpu":torch.get_rng_state(),
            "torch_cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"]);np.random.set_state(state["numpy"]);torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:torch.cuda.set_rng_state_all(state["torch_cuda"])


def atomic_torch_save(value,path):
    path=Path(path);temporary=path.with_name(path.name+".partial")
    torch.save(value,temporary);os.replace(temporary,path)
