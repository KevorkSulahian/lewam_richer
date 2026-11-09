"""Bounded native WSP qualification and injected-change pilot; no LLM calls."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .checkpoints import sha256_file
from .wsp_suite import check
from .wsp_store import WeightStore,PatchLimits
from .wsp_kernel import PersistentKernel
from .wsp_native import NativeBackend
from .wsp_controls import materialize_blind_copies
from .wsp_candidates import build_grid
from .wsp_io import atomic_json


def compare_prefix(prefix,reference,horizon):
    with np.load(prefix) as actual,np.load(reference) as saved:
        for name in ("actions","states"):
            if not np.array_equal(actual[name],saved[name][:horizon]):
                raise ValueError(f"adapter prefix {name} differs from saved source")
        if not np.array_equal(actual["rgb"],saved["rgb"][:horizon+1]):
            raise ValueError("adapter prefix RGB differs")
        for name in ("z","pad","noise","chunk","replan_step"):
            if not np.array_equal(actual[name],saved[name][:len(actual[name])]):
                raise ValueError(f"adapter prefix {name} differs")
        if not np.array_equal(actual["final_state"],saved["states"][horizon]):
            raise ValueError("adapter prefix final state differs")


def run(contract_path,output):
    contract_path=Path(contract_path);c=json.loads(contract_path.read_text())
    if c.get("status")!="authorized_frozen" or c.get("paid_cap_usd")!=0 or c.get("llm_call_cap")!=0:
        raise ValueError("native qualification contract required; no paid or LLM execution")
    setup=Path(c["setup_root"]);check(setup)
    if sha256_file(setup/"preparation_receipt.json")!=c["setup_receipt_sha256"]:
        raise ValueError("setup receipt mismatch")
    for file,digest in c["source_hashes"].items():
        if sha256_file(file)!=digest:
            raise ValueError("qualification source changed")
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();predictions=prefixes=episodes=actions=0
    atomic_json(output/"intent.json",dict(contract=c,contract_sha256=sha256_file(contract_path)))
    profiles=json.loads((setup/"profiles_private.json").read_text())
    catalog=json.loads((setup/"practice_catalog_private.json").read_text())
    config=json.loads((setup/"SETUP_CONTRACT.json").read_text())
    evidence=json.loads(Path(c["evidence"]).read_text())
    limits=PatchLimits(**c["patch_limits"])
    summaries={};rows=[]
    def remaining():
        value=c["maximum_seconds"]-(time.monotonic()-start)
        if value<=0:
            raise TimeoutError("qualification time budget exhausted; no retry")
        return value
    def status(stage,**extra):
        atomic_json(output/"status.json",dict(stage=stage,seconds=time.monotonic()-start,
            predictions=predictions,prefix_rollouts=prefixes,fault_episodes=episodes,simulator_actions=actions,**extra))
        print(json.dumps(dict(stage=stage,**extra)),flush=True)
    def adapter(profile,directory,patch=None,alternate_catalog=None):
        return NativeBackend(checkpoint=profile["checkpoint"],checkpoint_sha256=profile["checkpoint_sha256"],
            config=config["config"],config_sha256=config["config_sha256"],
            catalog=catalog if alternate_catalog is None else alternate_catalog,output=directory,
            editable=profile["editable"],limits=vars(limits),patch=patch,dataset=c["dataset"],
            dataset_sha256=c["dataset_sha256"],maximum_episode_seconds=min(c["maximum_episode_seconds"],remaining()))
    try:
        for label,profile in profiles.items():
            remaining();root=output/label;root.mkdir()
            store=WeightStore(Path(profile["checkpoint"]),expected_sha256=profile["checkpoint_sha256"],
                              editable=profile["editable"],limits=limits)
            store.export(root/"noop_patch")
            backend=adapter(profile,root/"attention",root/"noop_patch")
            snapshots=sorted(k for k,r in catalog.items() if r["kind"]=="snapshot")
            current=backend(dict(kind="snapshot",model="original",case_ids=snapshots,capture_attention=True))
            predictions+=len(snapshots)
            expected=evidence["models"][profile["identity"]]["observations"]
            for case_id,obs in zip(snapshots,expected):
                chunk=np.asarray(current[case_id]["original"]["action_chunk"],dtype=np.float32)
                if not np.array_equal(chunk,np.asarray(obs["action_chunk"],dtype=np.float32)):
                    raise ValueError(f"attention capture changed saved prediction: {label}/{case_id}")
            selected=c["parity_snapshot_ids"]
            plain=backend(dict(kind="snapshot",model="both",case_ids=selected,capture_attention=False))
            predictions+=2*len(selected)
            for case_id in selected:
                a=np.asarray(current[case_id]["original"]["action_chunk"],dtype=np.float32)
                if any(not np.array_equal(a,np.asarray(plain[case_id][m]["action_chunk"],dtype=np.float32))
                       for m in ("original","edited")):
                    raise ValueError("attention/no-op/native parity failed")
            status("attention_and_noop_verified",profile=label,exact_attention_predictions=len(snapshots))
            with PersistentKernel(Path(profile["checkpoint"]),root/"kernel",python=Path(sys.executable),
                    expected_sha256=profile["checkpoint_sha256"],editable=profile["editable"],limits=limits,
                    code_runs=2,cell_timeout=120,memory_gib=8) as kernel:
                kernel_result=kernel.run("# inspect every tensor, including encoder\n(len(NAMES), sum(load(n).numel() for n in NAMES))")
                if not kernel_result["ok"]:
                    raise ValueError(f"full checkpoint kernel failed: {kernel_result}")
                loaded=WeightStore(Path(profile["checkpoint"]),expected_sha256=profile["checkpoint_sha256"],
                                  editable=profile["editable"],limits=limits)
                loaded.import_patch(kernel.submission)
                if loaded.edited():
                    raise ValueError("read-only kernel unexpectedly edited weights")
            short_catalog=copy.deepcopy(catalog)
            for case_id in c["prefix_case_ids"]:
                short_catalog[case_id]["case"]["horizon"]=c["prefix_horizon"]
            prefix_backend=adapter(profile,root/"prefix",root/"noop_patch",short_catalog)
            result=prefix_backend(dict(kind="rollout",model="both",case_ids=c["prefix_case_ids"]))
            for case_id,outcomes in result.items():
                case_index=catalog[case_id]["case"]["index"]
                reference=Path(c["source_runs"][profile["identity"]])/"episodes"/f"{case_index:03d}"/"trace.npz"
                for name,record in outcomes.items():
                    prefix=root/"prefix/request_0000"/f"{case_id}_{name}"/"trace.npz"
                    compare_prefix(prefix,reference,c["prefix_horizon"])
                    prefixes+=1;actions+=record["steps"]
            status("native_prefix_verified",profile=label)
            vector=torch.ones(c["direction_size"])
            grid=build_grid(store,root/"direction_grid",parameter=c["direction_parameter"],direction=vector,
                strengths=c["strengths"],space="output",selected=c["direction_columns"],seed=c["direction_random_seed"])
            effects=[]
            case_id=c["direction_snapshot_id"]
            baseline=np.asarray(current[case_id]["original"]["action_chunk"],dtype=np.float32)
            for row in grid:
                remaining()
                if row["status"]!="prepared":
                    raise ValueError("prespecified engineering direction exceeded locked limits")
                candidate_backend=adapter(profile,root/"directions"/row["candidate"],root/"direction_grid"/row["candidate"])
                candidate=candidate_backend(dict(kind="snapshot",model="edited",case_ids=[case_id],capture_attention=False))
                predictions+=1
                chunk=np.asarray(candidate[case_id]["edited"]["action_chunk"],dtype=np.float32)
                effect=float(np.linalg.norm(chunk-baseline)/max(np.linalg.norm(baseline),1e-12))
                if row["strength"]==0 and not np.array_equal(chunk,baseline):
                    raise ValueError("zero-strength grid changed native prediction")
                effects.append(dict(strength=row["strength"],kind=row["kind"],relative_l2=effect,
                                    patch_stats=row["patch"]["stats"]))
                del candidate_backend;torch.cuda.empty_cache()
            atomic_json(root/"direction_effects.json",effects)
            summaries[label]=dict(identity=profile["identity"],attention_exact=len(snapshots),
                noop_exact=len(selected),kernel=kernel_result,prefix_exact=True,direction_effects=effects)
            del backend,prefix_backend,store,loaded;torch.cuda.empty_cache()
            status("profile_qualified",profile=label)
        key=json.loads((setup/"blind_controls_private.json").read_text())
        receipts=materialize_blind_copies(profiles,key,config["injected_change_families"],output/"controls",execution_enabled=True)
        for label,row in key.items():
            if row["variant"]=="unchanged":
                continue
            source=next(p for p in profiles.values() if p["identity"]==row["identity"])
            profile={**source,**{k:receipts[label][k] for k in ("checkpoint","checkpoint_sha256")}}
            backend=adapter(profile,output/"faults"/label)
            for case_id in c["fault_case_ids"]:
                remaining()
                result=backend(dict(kind="rollout",model="original",case_ids=[case_id]))
                outcome=result[case_id]["original"]
                episodes+=1;actions+=outcome["steps"]
                index=catalog[case_id]["case"]["index"]
                old=next(o for o in evidence["models"][row["identity"]]["observations"]
                         if o["case_index"]==index and o["trajectory_slot"]==evidence["models"][row["identity"]]["self_trajectory_slot"])
                rows.append(dict(label=label,identity=row["identity"],variant=row["variant"],case_index=index,
                    source_success=old["trajectory_outcome"],fault_success=outcome["success"],steps=outcome["steps"],
                    trace_sha256=outcome["trace_sha256"]))
                atomic_json(output/"fault_outcomes.json",rows)
                status("fault_episode_complete",control=label,case_index=index,success=outcome["success"])
            group=[r for r in rows if r["label"]==label]
            lost=sum(r["source_success"] and not r["fault_success"] for r in group)
            gained=sum(not r["source_success"] and r["fault_success"] for r in group)
            receipts[label].update(behavioral_fault_qualified=lost>gained,lost=lost,gained=gained,
                qualification="descriptive net degradation on first8 exposed practice starts, not significance or generality")
            atomic_json(output/"controls/private_qualification_receipts.json",receipts)
            del backend;torch.cuda.empty_cache()
        for profile in profiles.values():
            if sha256_file(profile["checkpoint"])!=profile["checkpoint_sha256"]:
                raise ValueError("source checkpoint changed")
        result=dict(status="complete",seconds=time.monotonic()-start,profiles=summaries,fault_outcomes=rows,
            predictions=predictions,prefix_rollouts=prefixes,fault_episodes=episodes,simulator_actions=actions,
            llm_calls=0,paid_jobs=0,source_immutable=True,mechanism_or_repair_claim=False)
        atomic_json(output/"completion.json",result)
        print(json.dumps({k:v for k,v in result.items() if k not in {"profiles","fault_outcomes"}}),flush=True)
        return result
    except BaseException as exc:
        atomic_json(output/"failure.json",dict(status="stopped_no_retry",error=f"{type(exc).__name__}: {exc}",
            seconds=time.monotonic()-start,predictions=predictions,prefixes=prefixes,fault_episodes=episodes,
            simulator_actions=actions))
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--contract",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();run(args.contract,args.output)
