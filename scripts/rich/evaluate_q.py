"""Run the pinned native evaluator with an audited, frozen Q allowlist."""
from pathlib import Path
import argparse
import importlib
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.splits import validate_evaluation,require_test_lock
from lewam.rich_supervision.provenance import atomic_json,file_sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q-artifacts",type=Path,required=True)
    parser.add_argument("--policy",required=True)
    parser.add_argument("--partition",choices=["validation","test"],required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--protocol",choices=["Q","FT_from_P"],default="Q")
    args=parser.parse_args()
    from hydra import initialize_config_dir,compose
    import h5py
    import numpy as np
    native=importlib.import_module("scripts.eval_lewam")
    split=json.loads((args.q_artifacts/"split.json").read_text())
    name="pilot_validation.json" if args.partition=="validation" else "sealed_test_initializations.json"
    manifest=json.loads((args.q_artifacts/name).read_text())
    validate_evaluation(manifest,split,args.partition)
    records=manifest["episodes"]
    # Verify every initialization against actual HDF5 source bytes.
    import os,hashlib
    checkpoint=Path(os.environ["STABLEWM_HOME"])/"checkpoints"/args.policy
    run=json.loads((checkpoint/("q_run.json" if args.protocol=="Q" else "ft_run.json")).read_text())
    if args.protocol=="FT_from_P":
        from lewam.rich_supervision.finetuning import validate_finetuning_run
        validate_finetuning_run(run,split["sha256"],args.partition)
    elif run["split_sha256"]!=split["sha256"] or run["fit_partition"]!="train":
        raise ValueError("Checkpoint is not a matched Q training-only model")
    if args.partition=="test":
        unlock=args.q_artifacts/"test_unlock.json"
        require_test_lock(args.partition,json.loads(unlock.read_text()) if unlock.exists() else None,split["sha256"])
    with h5py.File(Path(os.environ["STABLEWM_HOME"])/"datasets/toolhang.h5","r") as h:
        inventory={e["episode_id"]:e for e in split["episodes"]}
        for record in records:
            row=inventory[record["episode_id"]]["offset"]
            if hashlib.sha256(np.ascontiguousarray(h["state"][row]).tobytes()).hexdigest()!=record["state_sha256"]:
                raise ValueError("Restored initialization hash differs")
    def exact_allowlist(dataset,num_eval,seed,goal_offset_steps,**kwargs):
        if num_eval!=len(records) or seed!=manifest["policy_seed"] or not kwargs.get("full_traj"):
            raise ValueError("Native invocation differs from frozen Q rollout contract")
        return [r["ep_idx"] for r in records],[0]*len(records),[r["goal_offset"] for r in records]
    with initialize_config_dir(version_base="1.3",config_dir=str(ROOT/"configs/eval")):
        cfg=compose(config_name="toolhang",overrides=[f"policy={args.policy}",f"seed={manifest['policy_seed']}",
            f"eval.num_eval={len(records)}","eval.mode=lewam_policy","eval.full_traj=true","eval.task_only=true"])
    original=native.sample_eval_episodes
    native.sample_eval_episodes=exact_allowlist
    try:
        native.main.__wrapped__(cfg)
    finally:native.sample_eval_episodes=original
    atomic_json(args.output/"allowlist_receipt.json",{"status":"passed","partition":args.partition,
        "split_sha256":split["sha256"],"evaluation_sha256":manifest["sha256"],"episodes":len(records),
        "policy":args.policy,"native_evaluator_sha256":file_sha256(ROOT/"scripts/eval_lewam.py"),
        "protocol":args.protocol,"training_overlap":args.protocol=="FT_from_P",
        "fine_tuning_partition_overlap":False,"pretraining_overlap":args.protocol=="FT_from_P",
        "test_used_for_pilot":False,"episode_ids":[r["episode_id"] for r in records]})


if __name__=="__main__":main()
