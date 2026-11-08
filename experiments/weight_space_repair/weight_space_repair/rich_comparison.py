"""Rich-only replay on completed original discovery starts; never reruns original."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

import h5py
import numpy as np
import torch

from lewam.models.lewam import build_model
from lewam.rich_supervision.provenance import atomic_json
from lewam.rich_supervision.square_failure import classify
from lewam.rich_supervision.square_runtime import SquareRuntime
from scripts.rich.audit_fresh_failure_coverage import extract
from .checkpoints import load_state_dict, sha256_file
from .discovery import verify_trace
from .discovery_viewer import load_verified
from .native import configure, digest, rollout

RICH_SHA = "2fa4eefcc8cc668808ee0e0b9f3c2c5b170bd0e48a0442a7da8429a0c3f57f2e"
ORIGINAL_SHA = "9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae"


def validate(c):
    if c["partition"] != "discovery" or c["paid_cap_usd"] != 0 or c["retries"] != 0:
        raise ValueError("only no-retry, local discovery is authorized")
    if c["hashes"][c["checkpoint"]] != RICH_SHA or c["original_checkpoint_sha256"] != ORIGINAL_SHA:
        raise ValueError("wrong rich or original checkpoint identity")
    if c["maximum_seconds"] > 1200 or c["maximum_case_seconds"] > 90:
        raise ValueError("rich replay exceeds the 20-minute/90-second scope")
    if min(c["maximum_seconds"], c["maximum_case_seconds"]) <= 0:
        raise ValueError("positive runtime caps required")
    for path, expected in c["hashes"].items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"Required artifact unavailable: {path}; do not substitute a checkpoint")
        if sha256_file(path) != expected:
            raise ValueError(f"contract hash mismatch: {path}")
    needed = [c["checkpoint"], c["config"], c["dataset"], *c["source_files"]]
    if any(p not in c["hashes"] for p in needed):
        raise ValueError("all inputs and source files must be pinned")


def paired_counts(original, rich):
    a = {r["index"]: r for r in original}; b = {r["index"]: r for r in rich}
    if len(a) != len(original) or len(b) != len(rich) or a.keys() != b.keys():
        raise ValueError("paired discovery case identities differ")
    counts = dict(both_success=0, original_only_success=0, rich_only_success=0, both_failure=0)
    for i in a:
        for key in ("state_sha256", "xml_sha256", "rgb_sha256", "environment_seed", "flow_seed", "horizon"):
            if a[i]["case"][key] != b[i]["case"][key]:
                raise ValueError(f"paired initial state/noise mismatch: {i} {key}")
        first, second = a[i]["success"], b[i]["success"]
        key = "both_success" if first and second else "original_only_success" if first else "rich_only_success" if second else "both_failure"
        counts[key] += 1
    return counts


def run(contract_path):
    c = json.loads(Path(contract_path).read_text()); validate(c)
    original = Path(c["original_run"])
    original_done, original_rows = load_verified(original)
    cases = json.loads((original / "initializations.json").read_text())["records"]
    if len(cases) != 16 or original_done["episodes"] != 16:
        raise ValueError("expected the completed 16-start original discovery panel")
    if original_done["contract_sha256"] != c["original_contract_sha256"]:
        raise ValueError("original discovery contract mismatch")
    cfg = json.loads(Path(c["config"]).read_text())
    state_dict = load_state_dict(c["checkpoint"])
    model = build_model(cfg).cuda().eval().requires_grad_(False)
    model.load_state_dict(state_dict, strict=True)
    output = Path(c["output"]); output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "intent.json", dict(contract=c, contract_sha256=sha256_file(contract_path),
        model_label="Rich LeWAM D_s7_w5 pass5", original_rollouts_reused=16,
        original_rollouts_executed=0, policy_updates=0, llm_calls=0, paid_usd=0))
    for source in c["source_files"]:
        dest = output / "source" / Path(source).relative_to(Path(c["repository"]))
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, dest)
    started = time.monotonic(); runtime = None
    def remaining():
        left = c["maximum_seconds"] - (time.monotonic()-started)
        if left <= 0:
            raise TimeoutError("rich replay total cap reached; no automatic continuation")
        return min(left, c["maximum_case_seconds"])
    try:
        with h5py.File(c["dataset"]) as h:
            metadata = json.loads(h["data"].attrs["env_args"])
        runtime = SquareRuntime(metadata, seed=cases[0]["environment_seed"])
        # Verify every locked original start before rich inference. No new draws.
        for case in cases:
            remaining(); i = case["index"]; root = original / "starts" / f"{i:03d}"
            state = np.load(root / "state.npy"); xml = (root / "model.xml").read_text()
            if sha256_file(root / "model.xml") != case["xml_sha256"] or digest(state) != case["state_sha256"]:
                raise ValueError("original locked start changed")
            first = runtime.reset(xml, state, seed=case["environment_seed"])
            second = runtime.reset(xml, state, seed=case["environment_seed"])
            if digest(first) != case["rgb_sha256"] or not np.array_equal(first, second) or digest(runtime.state()) != case["state_sha256"]:
                raise ValueError("rich replay native reset differs from original")
        atomic_json(output / "initializations.json", dict(records=cases, new_initializations=0, original_run=str(original)))
        rows = []
        for case in cases:
            i = case["index"]; root = original / "starts" / f"{i:03d}"
            state = np.load(root / "state.npy"); xml = (root / "model.xml").read_text()
            runtime.reset(xml, state, seed=case["environment_seed"])
            task = runtime.env.env
            initial_z = float(task.sim.data.body_xpos[task.obj_body_id["SquareNut"], 2])
            directory = output / "episodes" / f"{i:03d}"
            outcome = rollout(model, cfg, runtime, xml, state, case, directory, maximum_seconds=remaining())
            with np.load(directory / "trace.npz") as trace:
                verify_trace(model, trace, outcome)
                with np.load(original / "episodes" / f"{i:03d}" / "trace.npz") as saved:
                    common = min(len(saved["noise"]), len(trace["noise"]))
                    if not np.array_equal(saved["noise"][:common], trace["noise"][:common]):
                        raise ValueError("actual original/rich action-flow noise prefixes differ")
                features = extract(runtime, np.concatenate([trace["states"][1:], trace["final_state"][None]]), initial_z)
            if bool(features["flags"][:, 3].any()) != outcome["success"]:
                raise ValueError("rich outcome does not reproduce from native states")
            np.savez_compressed(directory / "stages.npz", **features)
            row = dict(index=i, partition="discovery", model_label="Rich D_s7_w5 pass5", **outcome,
                category=classify(features["flags"], features["height"], features["near"]),
                max_raise_cm=float(features["height"].max()*100), stages_sha256=sha256_file(directory / "stages.npz"),
                prediction_replay_exact=True, terminal_success_reproduced=True, paired_noise_prefix_exact=True)
            atomic_json(directory / "verified.json", row); rows.append(row)
            atomic_json(output / "records.json", rows)
            status=dict(completed=len(rows), total=16, success=row["success"], category=row["category"], seconds=time.monotonic()-started)
            atomic_json(output / "status.json", status); print(json.dumps(status), flush=True)
        for name, value in model.state_dict().items():
            if not torch.equal(value.cpu(), state_dict[name]):
                raise ValueError("rich model state mutated")
        counts = paired_counts(original_rows, rows)
        atomic_json(output / "paired_counts.json", counts)
        result=dict(status="complete", partition="discovery", model_label="Rich LeWAM D_s7_w5 pass5",
            checkpoint_sha256=RICH_SHA, episodes=16, successes=sum(r["success"] for r in rows),
            simulator_actions=sum(r["steps"] for r in rows), seconds=time.monotonic()-started,
            source_immutable=True, original_rollouts_executed=0, original_rollouts_reused=16,
            paired_counts=counts, policy_updates=0, llm_calls=0, paid_usd=0,
            contract_sha256=sha256_file(contract_path), records_sha256=sha256_file(output / "records.json"),
            initializations_sha256=sha256_file(output / "initializations.json"))
        atomic_json(output / "completion.json", result); atomic_json(output / "status.json", result)
        return result
    except BaseException as exc:
        atomic_json(output / "failure.json", dict(status="incomplete", error=f"{type(exc).__name__}: {exc}")); raise
    finally:
        if runtime is not None: runtime.close()


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contract", type=Path, required=True)
    p.add_argument("--execute-local", action="store_true", required=True)
    a=p.parse_args(); configure(); print(json.dumps(run(a.contract), indent=2))
