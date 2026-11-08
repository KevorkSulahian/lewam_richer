"""Single-use, frozen-policy discovery collection. No fitting, edits or LLM calls."""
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
from lewam.rich_supervision.square_runtime import SquareRuntime
from scripts.rich.audit_fresh_failure_coverage import extract
from .checkpoints import load_state_dict, sha256_file
from .native import configure, digest, prepare_start, rollout


def validate_contract(c):
    if c["partition"] != "discovery" or c["paid_cap_usd"] != 0 or c["retries"] != 0:
        raise ValueError("only local discovery with zero paid spend/retries is supported")
    if not c["cases"] or len(c["cases"]) > 16 or c["horizon"] != 400:
        raise ValueError("authorized scope: at most 16 cases, 400-action horizon")
    for key in ("environment_seed", "flow_seed"):
        values = [r[key] for r in c["cases"]]
        if len(set(values)) != len(values) or any(type(v) is not int or v < 0 for v in values):
            raise ValueError(f"invalid or repeated {key}")
    if not 0 < c["maximum_seconds"] <= 1200 or not 0 < c["maximum_case_seconds"] <= 90:
        raise ValueError("runtime cap exceeds fixed discovery scope")
    for path, expected in c["hashes"].items():
        if sha256_file(path) != expected:
            raise ValueError(f"source hash mismatch: {path}")
    required = [c["checkpoint"], c["config"], c["dataset"], *c["excluded_initializations"]]
    if any(p not in c["hashes"] for p in required):
        raise ValueError("all assets/exclusion manifests must be hash-pinned")


def verify_trace(model, trace, outcome):
    n = outcome["steps"]
    if len(trace["rgb"]) != n+1 or len(trace["states"]) != n or len(trace["actions"]) != n:
        raise ValueError("unaligned trajectory columns")
    for key in ("states", "actions", "rgb", "final_state", "z", "noise", "chunk"):
        if not np.isfinite(trace[key]).all():
            raise ValueError(f"nonfinite {key}")
    device = next(model.parameters()).device
    # Replay actual native-call shapes to avoid batch-size numerical differences.
    for i in np.unique(np.linspace(0, len(trace["z"])-1, 3, dtype=int)):
        with torch.inference_mode():
            chunk = model.predict_actions(torch.from_numpy(trace["z"][i:i+1]).to(device),
                torch.from_numpy(trace["pad"][i:i+1]).to(device),
                action_noise=torch.from_numpy(trace["noise"][i:i+1]).to(device)).cpu().numpy()[0]
        if not np.array_equal(chunk, trace["chunk"][i]):
            raise ValueError("saved fixed-noise prediction replay differs")


def collect(contract_path):
    c = json.loads(Path(contract_path).read_text())
    validate_contract(c)
    output = Path(c["output"])
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "intent.json", dict(contract=c, contract_sha256=sha256_file(contract_path),
        policy_updates=0, llm_calls=0, paid_usd=0))
    snapshot = output / "source"; snapshot.mkdir()
    for path in c["source_files"]:
        target = snapshot / Path(path).relative_to(Path(c["repository"]))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    started = time.monotonic()
    runtime = None
    def remaining():
        left = c["maximum_seconds"] - (time.monotonic()-started)
        if left <= 0:
            raise TimeoutError("discovery total runtime exhausted; no automatic continuation")
        return min(left, c["maximum_case_seconds"])
    try:
        with h5py.File(c["dataset"]) as h:
            metadata = json.loads(h["data"].attrs["env_args"])
            excluded = {digest(np.asarray(d["states"][0], dtype=np.float64)) for d in h["data"].values()}
        excluded_rgb = set()
        excluded_seeds = set()
        for path in c["excluded_initializations"]:
            manifest = json.loads(Path(path).read_text())
            for r in manifest.get("records", [manifest]):
                excluded.add(r.get("state_sha256", r.get("initial_state_sha256")))
                excluded_rgb.add(r.get("rgb_sha256", r.get("initial_rgb_sha256")))
                if "environment_seed" in r:
                    excluded_seeds.add(r["environment_seed"])
        # ALL starts are locked before any inference/outcome; no success/failure quotas.
        cases = []
        for i, seeds in enumerate(c["cases"]):
            remaining()
            if seeds["environment_seed"] in excluded_seeds:
                raise ValueError("previously used environment seed")
            case = prepare_start(metadata, seeds["environment_seed"], seeds["flow_seed"],
                                 c["horizon"], output / "starts" / f"{i:03d}")
            if case["state_sha256"] in excluded or case["rgb_sha256"] in excluded_rgb:
                raise ValueError("duplicate/exposed initialization; stop without replacement")
            excluded.add(case["state_sha256"]); excluded_rgb.add(case["rgb_sha256"])
            cases.append(dict(index=i, partition="discovery", **case))
        atomic_json(output / "initializations.json", dict(records=cases, inference_calls=0))
        cfg = json.loads(Path(c["config"]).read_text())
        source = load_state_dict(c["checkpoint"])
        model = build_model(cfg).cuda().eval().requires_grad_(False)
        model.load_state_dict(source, strict=True)
        rows = []
        runtime = SquareRuntime(metadata, seed=cases[0]["environment_seed"])
        for case in cases:
            i = case["index"]
            root = output / "starts" / f"{i:03d}"
            state = np.load(root / "state.npy"); xml = (root / "model.xml").read_text()
            runtime.reset(xml, state, seed=case["environment_seed"])
            task = runtime.env.env
            initial_z = float(task.sim.data.body_xpos[task.obj_body_id["SquareNut"], 2])
            directory = output / "episodes" / f"{i:03d}"
            outcome = rollout(model, cfg, runtime, xml, state, case, directory, maximum_seconds=remaining())
            with np.load(directory / "trace.npz", allow_pickle=False) as z:
                verify_trace(model, z, outcome)
                post = np.concatenate([z["states"][1:], z["final_state"][None]])
                # Existing descriptive native phase rules, not an inferred mechanism.
                features = extract(runtime, post, initial_z)
            if bool(features["flags"][:, 3].any()) != outcome["success"]:
                raise ValueError("saved native success does not reproduce from states")
            from lewam.rich_supervision.square_failure import classify
            np.savez_compressed(directory / "stages.npz", **features)
            row = dict(index=i, partition="discovery", **outcome,
                category=classify(features["flags"], features["height"], features["near"]),
                max_raise_cm=float(features["height"].max()*100),
                stages_sha256=sha256_file(directory / "stages.npz"), prediction_replay_exact=True,
                terminal_success_reproduced=True)
            atomic_json(directory / "verified.json", row)
            rows.append(row)
            atomic_json(output / "records.json", rows)
            atomic_json(output / "status.json", dict(stage="collecting", completed=len(rows), total=len(cases),
                elapsed_seconds=time.monotonic()-started))
            print(json.dumps(dict(completed=len(rows), total=len(cases), success=row["success"],
                                 category=row["category"], steps=row["steps"])), flush=True)
        for name, value in model.state_dict().items():
            if not torch.equal(value.cpu(), source[name]):
                raise ValueError(f"frozen model mutated: {name}")
        if sha256_file(c["checkpoint"]) != c["hashes"][c["checkpoint"]]:
            raise ValueError("source checkpoint bytes changed")
        result = dict(status="complete", partition="discovery", episodes=len(rows),
            successes=sum(r["success"] for r in rows), simulator_actions=sum(r["steps"] for r in rows),
            seconds=time.monotonic()-started, source_immutable=True, policy_updates=0, llm_calls=0, paid_usd=0,
            contract_sha256=sha256_file(contract_path), records_sha256=sha256_file(output / "records.json"),
            initializations_sha256=sha256_file(output / "initializations.json"))
        atomic_json(output / "completion.json", result)
        atomic_json(output / "status.json", result)
        return result
    except BaseException as exc:
        atomic_json(output / "failure.json", dict(status="incomplete", error=f"{type(exc).__name__}: {exc}"))
        raise
    finally:
        if runtime is not None:
            runtime.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contract", type=Path, required=True)
    p.add_argument("--execute-local", action="store_true", required=True)
    a = p.parse_args()
    configure()
    print(json.dumps(collect(a.contract), indent=2))
