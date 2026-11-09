"""Explicit future local run entry point. Prepared setup contracts are rejected."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .checkpoints import sha256_file
from .wsp_kernel import PersistentKernel
from .wsp_native import NativeBackend
from .wsp_service import ForwardService
from .wsp_session import CodexTransport,run_session
from .wsp_store import PatchLimits,patch_identity
from .wsp_suite import check


def execute(contract_path,output):
    contract=json.loads(Path(contract_path).read_text())
    # This guard runs before inspecting credentials, constructing a backend/kernel,
    # importing native model code, or creating output directories.
    if contract.get("execution_enabled") is not True or contract.get("status")!="authorized_frozen":
        raise PermissionError("prepared setup cannot execute; runs are disabled")
    if (contract.get("paid_cap_usd")!=0 or contract.get("model")!="gpt-6-astra"
            or contract.get("reasoning_effort")!="max"):
        raise ValueError("this reference-style setup requires Astra/max and zero paid spend")
    limits=PatchLimits(**contract["patch_limits"])
    for name in ("max_llm_turns","kernel_code_runs","cell_timeout_seconds","kernel_memory_gib",
                 "minimum_native_validation_episodes","maximum_episode_seconds","llm_timeout_seconds"):
        if type(contract.get(name)) is not int or contract[name]<1:
            raise ValueError(f"positive frozen limit required: {name}")
    for name in ("snapshot_policy_predictions","practice_policy_episodes"):
        if type(contract.get(name)) is not int or contract[name]<0:
            raise ValueError(f"nonnegative frozen budget required: {name}")
    setup=Path(contract["setup_root"])
    if sha256_file(setup/"preparation_receipt.json")!=contract["setup_receipt_sha256"]:
        raise ValueError("setup receipt not bound")
    check(setup)
    profile=json.loads((setup/"profiles_private.json").read_text())[contract["profile"]]
    catalog=json.loads((setup/"practice_catalog_private.json").read_text())
    control=contract.get("control_label")
    if control is not None:
        key=json.loads((setup/"blind_controls_private.json").read_text())
        if key[control]["identity"]!=profile["identity"]:
            raise ValueError("blind control/source profile mismatch")
        receipts=Path(contract["control_receipt_file"])
        if sha256_file(receipts)!=contract["control_receipt_sha256"]:
            raise ValueError("controlled-copy receipts not bound")
        row=json.loads(receipts.read_text())[control]
        if row["source_sha256"]!=profile["checkpoint_sha256"]:
            raise ValueError("controlled copy lineage mismatch")
        profile={**profile,"checkpoint":row["checkpoint"],"checkpoint_sha256":row["checkpoint_sha256"]}
        prompt_path=setup/f"{control}_audit_prompt.txt"
    else:
        prompt_path=setup/f"{contract['profile']}_repair_prompt.txt"
    prompt=prompt_path.read_text()
    if contract["prompt_sha256"]!=sha256_file(prompt_path):
        raise ValueError("prompt not selected before execution")
    output=Path(output).resolve()
    if output.exists():
        raise FileExistsError("run output already exists; no automatic resume/retry")
    # Parent is private; kernel/driver create separate single-use children.
    output.mkdir(parents=True,mode=0o700)
    setup_contract=json.loads((setup/"SETUP_CONTRACT.json").read_text())
    with PersistentKernel(Path(profile["checkpoint"]),output/"kernel",python=Path(contract["python"]),
            expected_sha256=profile["checkpoint_sha256"],editable=profile["editable"],limits=limits,
            code_runs=contract["kernel_code_runs"],cell_timeout=contract["cell_timeout_seconds"],
            memory_gib=contract["kernel_memory_gib"]) as kernel:
        kernel.start()
        class Adapter:
            def __call__(self,request):
                # Refresh edited weights at every dispatch, retaining no stale candidate model.
                backend=NativeBackend(checkpoint=profile["checkpoint"],checkpoint_sha256=profile["checkpoint_sha256"],
                    config=setup_contract["config"],config_sha256=setup_contract["config_sha256"],
                    catalog=catalog,output=output/"kernel/work/forward",editable=profile["editable"],
                    limits=vars(limits),patch=kernel.submission,dataset=contract["dataset"],
                    dataset_sha256=contract["dataset_sha256"],maximum_episode_seconds=contract["maximum_episode_seconds"])
                return backend(request)
        service=ForwardService(output/"forward_requests",execution_enabled=True,case_catalog=catalog,
            budgets=dict(snapshot=contract["snapshot_policy_predictions"],rollout=contract["practice_policy_episodes"]),
            backend=Adapter(),candidate_identity=lambda:patch_identity(kernel.submission) if kernel.submission else None)
        transport=CodexTransport(Path(contract["codex_home"]),timeout=contract["llm_timeout_seconds"])
        return run_session(contract,output/"session",prompt=prompt,kernel=kernel,service=service,transport=transport)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--contract",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    execute(args.contract,args.output)
