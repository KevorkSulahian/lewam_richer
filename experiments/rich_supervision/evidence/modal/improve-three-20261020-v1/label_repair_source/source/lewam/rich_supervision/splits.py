"""Immutable episode grouping, train-only statistics and evaluation allowlists."""
from __future__ import annotations

import hashlib
import json
import random
import re


def content_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def grouped_split(episodes: list[dict], dataset_sha256: str, *, seed: int = 20261018,
                  counts: dict | None = None) -> dict:
    """Keep exact duplicate trajectories/initial states/images in one partition."""
    counts = counts or {"train": 120, "validation": 30, "test": 50}
    records = sorted(episodes, key=lambda row: row["episode_id"])
    ids = [row["episode_id"] for row in records]
    if len(set(ids)) != len(ids) or sum(counts.values()) != len(ids):
        raise ValueError("Unique episode inventory must match requested counts")
    parent = {key: key for key in ids}
    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    seen = {}
    for row in records:
        for field in ("initial_state_sha256", "initial_rgb_sha256", "trajectory_sha256", "lineage_id"):
            value = row.get(field)
            if value:
                key = (field, value)
                if key in seen:
                    parent[find(row["episode_id"])] = find(seen[key])
                seen[key] = row["episode_id"]
    groups = {}
    for key in ids:
        groups.setdefault(find(key), []).append(key)
    ordered = sorted(groups.values(), key=lambda group: tuple(group))
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=len, reverse=True)
    remaining = dict(counts)
    assigned = {name: [] for name in counts}
    for group in ordered:
        eligible = [name for name, size in remaining.items() if size >= len(group)]
        if not eligible:
            raise ValueError("Duplicate groups cannot meet frozen counts; revise the split before training")
        name = max(eligible, key=lambda key: (remaining[key] / counts[key], remaining[key], key))
        assigned[name].extend(group)
        remaining[name] -= len(group)
    if any(remaining.values()):
        raise ValueError("Split allocation incomplete")
    assigned = {key: sorted(value) for key, value in assigned.items()}
    manifest = {"schema_version": 1, "protocol": "Q", "dataset_sha256": dataset_sha256,
        "split_seed": seed, "episode_counts": counts, "partitions": assigned,
        "groups": sorted([sorted(g) for g in groups.values()]), "episodes": records,
        "duplicate_policy": "group exact initial RGB, initial state, trajectory or declared lineage",
        "lineage_limitation": "Unrecorded shared collection lineage cannot be inferred from exact hashes"}
    manifest["sha256"] = content_hash(manifest)
    validate_split(manifest)
    return manifest


def validate_split(manifest: dict) -> None:
    expected = manifest["sha256"]
    if content_hash({k: v for k, v in manifest.items() if k != "sha256"}) != expected:
        raise ValueError("Split content hash differs")
    sets = {name: set(values) for name, values in manifest["partitions"].items()}
    names = list(sets)
    for i, name in enumerate(names):
        if len(sets[name]) != len(manifest["partitions"][name]) or len(sets[name]) != manifest["episode_counts"][name]:
            raise ValueError("Duplicate or incorrect partition count")
        for other in names[i+1:]:
            if sets[name] & sets[other]:
                raise ValueError("Episode leakage")
    if set.union(*sets.values()) != {row["episode_id"] for row in manifest["episodes"]}:
        raise ValueError("Partitions do not cover inventory")
    for group in manifest["groups"]:
        if sum(bool(set(group) & values) for values in sets.values()) != 1:
            raise ValueError("Duplicate group crosses partitions")


def train_action_statistics(actions, manifest):
    import numpy as np
    validate_split(manifest)
    allowed = set(manifest["partitions"]["train"])
    rows = np.concatenate([np.arange(e["offset"], e["offset"]+e["length"])
                           for e in manifest["episodes"] if e["episode_id"] in allowed])
    values = np.asarray(actions)[rows].astype(np.float64)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Training actions must be finite and nonempty")
    mean, std = values.mean(0), values.std(0, ddof=1)
    std[std == 0] = 1
    result = {"schema_version": 1, "split_sha256": manifest["sha256"], "fit_partition": "train",
        "row_count": len(rows), "ddof": 1, "action_mean": mean.astype(np.float32).tolist(),
        "action_std": std.astype(np.float32).tolist(), "row_indices_sha256": hashlib.sha256(rows.astype('<i8').tobytes()).hexdigest()}
    result["sha256"] = content_hash(result)
    return result


def evaluation_manifest(split, partition: str, *, count: int, seed: int):
    validate_split(split)
    if partition not in {"validation", "test"}:
        raise ValueError("Q rollouts may only restore validation or test episodes")
    ids = list(split["partitions"][partition])
    if count > len(ids) or count < 1:
        raise ValueError("Requested unique rollout count exceeds partition")
    random.Random(seed).shuffle(ids)
    chosen = set(ids[:count])
    records = [{"episode_id": e["episode_id"], "ep_idx": e["ep_idx"], "start_step": 0,
                "state_sha256": e["initial_state_sha256"], "goal_offset": e["length"]-1,
                "budget": 2*(e["length"]-1)} for e in split["episodes"] if e["episode_id"] in chosen]
    result = {"schema_version": 1, "protocol": "Q", "partition": partition,
        "split_sha256": split["sha256"], "policy_seed": seed, "episodes": records}
    result["sha256"] = content_hash(result)
    validate_evaluation(result, split, partition)
    return result


def validate_evaluation(evaluation, split, partition):
    validate_split(split)
    if evaluation["split_sha256"] != split["sha256"] or evaluation["partition"] != partition:
        raise ValueError("Wrong evaluation split or role")
    if content_hash({k:v for k,v in evaluation.items() if k != "sha256"}) != evaluation["sha256"]:
        raise ValueError("Evaluation hash differs")
    allowed = set(split["partitions"][partition])
    inventory = {e["episode_id"]: e for e in split["episodes"]}
    seen = set()
    for row in evaluation["episodes"]:
        key = row["episode_id"]
        if key not in allowed or key in seen or row["start_step"] != 0:
            raise ValueError("Disallowed or duplicate initialization")
        source = inventory[key]
        if (row["ep_idx"] != source["ep_idx"] or row["state_sha256"] != source["initial_state_sha256"]
                or row["goal_offset"] != source["length"]-1 or row["budget"] != 2*(source["length"]-1)):
            raise ValueError("Initialization or budget differs from source")
        seen.add(key)


def require_test_lock(partition: str, lock: dict | None, split_sha256: str):
    if partition=="validation":return
    if (partition!="test" or not lock or lock.get("status")!="locked"
            or lock.get("split_sha256")!=split_sha256 or not lock.get("locked_at")
            or not re.fullmatch(r"[a-f0-9]{64}",lock.get("protocol_sha256",""))):
        raise ValueError("Final test is sealed until a dated study protocol is locked")
