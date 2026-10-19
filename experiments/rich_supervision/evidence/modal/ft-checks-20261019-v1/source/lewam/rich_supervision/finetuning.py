"""Contracts for continuing P weights without changing their action semantics."""
import math
from .splits import content_hash

SOURCE_POLICY="p_tc_seed42-20261019-v1"
SOURCE_SHA256="f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0"
PROTOCOL="FT_from_P"


def source_statistics(source_config,expected_architecture,source_config_sha256):
    for key,value in expected_architecture.items():
        if source_config.get(key)!=value:
            raise ValueError(f"Pretrained architecture differs at {key}")
    dim=expected_architecture["action_raw_dim"]
    mean,std=source_config.get("action_mean",[]),source_config.get("action_std",[])
    if (len(mean)!=dim or len(std)!=dim or not all(math.isfinite(x) for x in [*mean,*std])
            or any(x<=0 for x in std)):
        raise ValueError("Invalid pretrained action normalization")
    result={"action_mean":list(mean),"action_std":list(std),"fit_partition":"source_pretraining_pool",
        "source_config_sha256":source_config_sha256,"refitted_for_finetuning":False}
    result["sha256"]=content_hash(result)
    return result


def validate_finetuning_run(run,split_sha256,partition):
    if partition!="validation":raise ValueError("P-initialized experiment does not unlock the Q test")
    if (run.get("protocol")!=PROTOCOL or run.get("split_sha256")!=split_sha256
            or run.get("fit_partition") not in {"none","train"}
            or run.get("initial_checkpoint_sha256")!=SOURCE_SHA256
            or run.get("pretraining_evaluation_overlap") is not True
            or run.get("normalization_source")!="unchanged_P_checkpoint"):
        raise ValueError("Fine-tuning provenance is missing or misleading")
