"""Contract-driven matched native evaluation and initialization-clustered analysis.

No implicit runs, seed selection, retries or LLM calls. All numeric budgets are
caller-supplied choices. Confirmation additionally requires a pre-existing lock
binding this exact contract and selected checkpoints before execution.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from lewam.rich_supervision.provenance import atomic_json
from .checkpoints import load_state_dict, sha256_file
from .native import configure, digest, prepare_start, rollout


def summarize(rows, *, replicates, seed):
    """Resample whole initializations, retaining every matched flow draw."""
    if replicates < 1 or not rows:
        raise ValueError("nonempty paired outcomes and positive bootstrap count required")
    arms = set(rows[0]["outcomes"])
    if "A" not in arms or len(arms) < 2:
        raise ValueError("frozen A and a comparison arm are required")
    seen, groups = set(), {}
    for row in rows:
        key = (row["initialization"], row["flow_seed"])
        if key in seen or set(row["outcomes"]) != arms:
            raise ValueError("duplicate pair or missing arm")
        if any(type(value) is not bool for value in row["outcomes"].values()):
            raise ValueError("success outcomes must be booleans")
        seen.add(key)
        groups.setdefault(row["initialization"], []).append(row)
    draws = [{r["flow_seed"] for r in g} for g in groups.values()]
    if any(d != draws[0] for d in draws):
        raise ValueError("initializations have unequal flow seed sets")
    result = {}
    references = ["A"] + (["D"] if "D" in arms else [])
    for reference in references:
        for arm in sorted(arms - {reference}):
            delta = np.array([np.mean([int(r["outcomes"][arm])-int(r["outcomes"][reference]) for r in g])
                              for g in groups.values()])
            rng = np.random.default_rng(seed)
            bootstrap = np.concatenate([delta[rng.integers(0, len(delta), (min(1000, replicates-i), len(delta)))].mean(1)
                                        for i in range(0, replicates, 1000)])
            repaired = sum(not r["outcomes"][reference] and r["outcomes"][arm] for r in rows)
            regressed = sum(r["outcomes"][reference] and not r["outcomes"][arm] for r in rows)
            successes = sum(r["outcomes"][reference] for r in rows)
            result[f"{arm}_minus_{reference}"] = dict(difference=float(delta.mean()),
                paired_interval95=np.quantile(bootstrap, [.025, .975]).tolist() if len(groups) > 1 else None,
                uncertainty_estimable=len(groups) > 1,
                repaired=int(repaired), regressed=int(regressed),
                conditional_preservation=(successes-regressed)/successes if successes else None,
                independent_initializations=len(groups), paired_rollouts=len(rows),
                bootstrap_replicates=replicates, bootstrap_seed=seed)
    return result


def validate_contract(c, contract_path):
    if c["stage"] not in {"engineering", "development", "confirmation"} or c["paid_cap_usd"] != 0:
        raise ValueError("unsupported stage or paid scope")
    for key in ("horizon", "maximum_seconds", "maximum_case_seconds", "bootstrap_replicates"):
        if type(c[key]) is not int or c[key] <= 0:
            raise ValueError(f"positive integer required: {key}")
    if c["horizon"] > 400:
        raise ValueError("native Square horizon exceeds supported 400-action protocol")
    for key in ("environment_seeds", "flow_seeds"):
        values = c[key]
        if not values or any(type(v) is not int or v < 0 for v in values) or len(set(values)) != len(values):
            raise ValueError(f"unique nonnegative seeds required: {key}")
    if c["stage"] != "engineering" and len(c["environment_seeds"]) < 2:
        raise ValueError("research comparison needs multiple independent initializations")
    if set(c["arms"]) - set("ABCDEF") or "A" not in c["arms"] or len(c["arms"]) < 2:
        raise ValueError("arms must include frozen A and at least one of B-F")
    if c["hashes"][c["arms"]["A"]] != c["source_checkpoint_sha256"]:
        raise ValueError("A must be the original frozen source checkpoint")
    from .proposals import EditBudget
    if set(c["arm_budgets"]) != set(c["arms"]) - {"A"}:
        raise ValueError("explicit per-arm edit budgets required")
    for budget in c["arm_budgets"].values():
        EditBudget(**budget)
    paths = [c["config"], c["dataset"], *c["arms"].values(), *c["excluded_initializations"]]
    if c["stage"] == "confirmation":
        lock = Path(c["selection_lock"])
        saved = json.loads(lock.read_text())
        if saved["contract_sha256"] != sha256_file(contract_path) or saved["status"] != "frozen":
            raise ValueError("confirmation selection lock does not bind this contract")
        if set(c["arms"]) != set("ABCDEF"):
            raise ValueError("confirmation requires all six specification arms")
        # The explicit lock is a human research decision, not proof of historical secrecy.
        if saved.get("confirmation_outcomes_opened") is not False:
            raise ValueError("confirmation was already opened")
    for path in paths:
        if path not in c["hashes"] or sha256_file(path) != c["hashes"][path]:
            raise ValueError(f"contract source hash mismatch: {path}")


def checkpoint_diff(source, candidate):
    """Compare saved values, including immutable boolean attention-mask buffers."""
    from .offline_specificity import _ELIGIBLE
    if source.keys() != candidate.keys():
        raise ValueError("checkpoint state keys differ")
    count, squared, maximum = 0, 0., 0.
    for name, value in candidate.items():
        changed = int((value != source[name]).sum())
        if not changed:
            continue
        if not _ELIGIBLE.fullmatch(name):
            raise ValueError(f"changed non-eligible source state: {name}")
        difference = value.double() - source[name].double()
        count += changed
        squared += float(difference.square().sum())
        maximum = max(maximum, float(difference.abs().max()))
    return count, squared**.5, maximum


def run(contract_path, output):
    import h5py
    from lewam.models.lewam import build_model
    from lewam.rich_supervision.square_runtime import SquareRuntime
    c = json.loads(Path(contract_path).read_text())
    validate_contract(c, contract_path)
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    atomic_json(output / "intent.json", dict(contract=c, contract_sha256=sha256_file(contract_path),
        scope="engineering only" if c["stage"] == "engineering" else c["stage"], llm_calls=0, paid_usd=0))
    runtime = None
    def remaining():
        left = c["maximum_seconds"] - (time.monotonic()-start)
        if left <= 0:
            raise TimeoutError("comparison wall-time cap exhausted")
        return min(left, c["maximum_case_seconds"])
    try:
        cfg = json.loads(Path(c["config"]).read_text())
        with h5py.File(c["dataset"]) as h:
            metadata = json.loads(h["data"].attrs["env_args"])
            excluded = {digest(np.asarray(d["states"][0], dtype=np.float64)) for d in h["data"].values()}
        excluded_rgb = set()
        for path in c["excluded_initializations"]:
            data = json.loads(Path(path).read_text())
            for r in data["records"]:
                excluded.add(r.get("state_sha256", r.get("initial_state_sha256")))
                excluded_rgb.add(r.get("rgb_sha256", r.get("initial_rgb_sha256")))
        models = {}
        for arm, path in c["arms"].items():
            model = build_model(cfg).cuda().eval().requires_grad_(False)
            model.load_state_dict(load_state_dict(path), strict=True)
            models[arm] = model
        # All edited checkpoints must preserve encoder and non-eligible source state.
        source = models["A"].state_dict()
        edit_diffs = {}
        for arm, model in models.items():
            count, l2, maximum = checkpoint_diff(source, model.state_dict())
            total = sum(p.numel() for p in model.parameters())
            edit_diffs[arm] = dict(changed_parameters=count, changed_fraction=count/total,
                                  delta_l2=l2, max_abs_delta=maximum)
            if arm != "A":
                from .checkpoints import _exceeds_budget
                b = c["arm_budgets"][arm]
                if (count > b["max_changed_parameters"] or count/total > b["max_fraction"]
                        or _exceeds_budget(maximum, b["max_abs_delta"])
                        or _exceeds_budget(l2, b["max_l2_delta"])):
                    raise ValueError(f"{arm} checkpoint exceeds its locked edit budget")
        atomic_json(output / "checkpoint_diffs.json", edit_diffs)
        # Lock factory starts before observing any arm's behavior.
        starts = []
        for i, seed in enumerate(c["environment_seeds"]):
            remaining()
            case = prepare_start(metadata, seed, c["flow_seeds"][0], c["horizon"], output / "starts" / str(i))
            if case["state_sha256"] in excluded or case["rgb_sha256"] in excluded_rgb:
                raise ValueError("duplicate/exposed initialization; stop without replacement")
            excluded.add(case["state_sha256"]); excluded_rgb.add(case["rgb_sha256"])
            starts.append(case)
        atomic_json(output / "initializations.json", dict(records=starts))
        rows = []
        runtime = SquareRuntime(metadata, seed=c["environment_seeds"][0])
        arms = sorted(models)
        for i, case in enumerate(starts):
            state = np.load(output / "starts" / str(i) / "state.npy")
            xml = (output / "starts" / str(i) / "model.xml").read_text()
            for j, flow_seed in enumerate(c["flow_seeds"]):
                matched = {**case, "flow_seed": flow_seed}
                outcomes, details = {}, {}
                # Rotate execution order, independent of outcomes.
                shift = (i+j) % len(arms)
                for arm in arms[shift:] + arms[:shift]:
                    detail = rollout(models[arm], cfg, runtime, xml, state, matched,
                        output / "evaluations" / f"{i}_{j}_{arm}", maximum_seconds=remaining())
                    outcomes[arm] = detail["success"]; details[arm] = detail
                rows.append(dict(initialization=i, flow_seed=flow_seed, outcomes=outcomes, details=details))
                atomic_json(output / "records.json", rows)
        summary = summarize(rows, replicates=c["bootstrap_replicates"], seed=c["bootstrap_seed"])
        atomic_json(output / "summary.json", dict(stage=c["stage"], comparisons=summary,
            checkpoint_diffs=edit_diffs, seconds=time.monotonic()-start,
            interpretation="engineering pipeline check, not task evidence" if c["stage"] == "engineering"
                           else "fixed checkpoint comparison; replication and selection limitations apply"))
        atomic_json(output / "completion.json", dict(status="complete", contract_sha256=sha256_file(contract_path),
            files={name: sha256_file(output / name) for name in
                   ("records.json", "summary.json", "initializations.json", "checkpoint_diffs.json")}))
        return summary
    except BaseException as exc:
        atomic_json(output / "failure.json", dict(status="incomplete", error=f"{type(exc).__name__}: {exc}"))
        raise
    finally:
        if runtime is not None:
            runtime.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contract", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--execute-local", action="store_true", required=True)
    a = p.parse_args()
    configure()
    print(json.dumps(run(a.contract, a.output), indent=2))


if __name__ == "__main__":
    main()
