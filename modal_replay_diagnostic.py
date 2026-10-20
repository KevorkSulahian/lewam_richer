"""Six bounded replay-prefix diagnostics; no training or full task evaluation."""
from pathlib import Path
import json
import shutil
import sys
import time
import modal
from modal_lewam import image as base_image, volume, STORAGE, REMOTE
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now, verify_source_snapshot
from lewam.rich_supervision.remote_runtime import run_logged, evidence_bundle, extract_evidence, validate_run_id

ROOT = Path(__file__).resolve().parent
if not (ROOT / "pyproject.toml").exists(): ROOT = REMOTE
app = modal.App("lewam-evaluation-replay-diagnostic")
image = (base_image.add_local_file(ROOT / "modal_lewam.py", "/root/modal_lewam.py")
         .add_local_dir(ROOT / "tests/rich_supervision", "/root/lewam/tests/rich_supervision"))


@app.function(image=image, env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, gpu="L40S",
    cpu=(8, 8), memory=(98304, 98304), volumes={str(STORAGE): volume},
    timeout=1200, startup_timeout=600, retries=0, max_containers=1,
    single_use_containers=True, scaledown_window=2)
def run(run_id: str):
    import numpy as np
    from lewam.rich_supervision.replay import compare_numeric, compare_hash_rows
    validate_run_id(run_id); start = time.monotonic(); deadline = start + 1020
    output = STORAGE / "results/rich_supervision/modal" / run_id / "replay_diagnostic"
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "started.json", {"created_at": utc_now(), "steps": 32, "starts": 20,
        "processes": 4, "continuation_of": "replay-prefix-20261020-v1", "training": False, "task_success_benchmark": False, "test_evaluated": False,
        "function_cap_seconds": 1200, "shared_child_deadline_seconds": 1020})
    volume.commit(); completed = []; comparisons = {}
    try:
        verified = verify_source_snapshot(REMOTE, REMOTE / "experiments/rich_supervision/evidence/phase0/upstream_snapshot.json")
        atomic_json(output / "protected_source_verification.json", verified)
        assert verified["status"] == "passed"
        test = run_logged([sys.executable, "-m", "pytest", "tests/rich_supervision/test_replay.py", "-q",
            f"--junitxml={output}/tests.xml"], root=REMOTE, output=output, name="tests", timeout=60, commit=volume.commit)
        assert test["status"] == "passed"
        # Keep valid native prefixes from V1; repair only the pre-action constructor failure.
        previous = STORAGE / "results/rich_supervision/modal/replay-prefix-20261020-v1/replay_diagnostic"
        old = json.loads((previous / "summary.json").read_text())
        assert old["completed"] == ["native_0", "native_1"] and old["status"] == "failed"
        for repeat in [0, 1]:
            shutil.copytree(previous / f"native_{repeat}", output / f"native_{repeat}")
            completed.append(f"native_{repeat}")
        shutil.copyfile(previous / "native_comparison.json", output / "native_comparison.json")
        comparisons["native"] = old["comparisons"]["native"]
        atomic_json(output / "continuation.json", {"previous_run_id": "replay-prefix-20261020-v1",
            "previous_error": old["error"], "native_reused_not_repeated": True,
            "repair": "Seed MujocoEnv base constructor; ToolHang task constructor rejects seed keyword.",
            "new_prefix_processes": 4, "previous_prefix_processes": 2, "failed_seeded_actions": 0})
        for variant in ["seeded", "deterministic"]:
            for repeat in [0, 1]:
                name = f"{variant}_{repeat}"
                atomic_json(output / "progress.json", {"phase": name, "completed": completed, "updated_at": utc_now()})
                remaining = int(deadline - time.monotonic())
                if remaining < 60: raise TimeoutError("Shared diagnostic deadline exhausted")
                command = run_logged([sys.executable, "scripts/rich/diagnose_replay.py", "--variant", variant,
                    "--repeat", str(repeat), "--output", str(output / name)], root=REMOTE, output=output,
                    name=name, timeout=min(360, remaining), commit=volume.commit)
                if command["status"] != "passed": raise RuntimeError(f"Failed {name}; no adaptive retry")
                completed.append(name); volume.commit()
                print(json.dumps({"completed": name}), flush=True)
            left = json.loads((output / f"{variant}_0/outcome.json").read_text())
            right = json.loads((output / f"{variant}_1/outcome.json").read_text())
            with np.load(output / f"{variant}_0/traces.npz") as a, np.load(output / f"{variant}_1/traces.npz") as b:
                assert set(a.files) == set(b.files)
                fields = {key: compare_numeric(a[key], b[key]) for key in a.files}
                per_step = {}
                for key in ["actions", "states"]:
                    per_step[key] = [float(np.nanmax(np.abs(a[key][i].astype(float) - b[key][i].astype(float)))) for i in range(32)]
                comparison = {"status": "compared", "variant": variant,
                    "actions": fields["actions"], "states": fields["states"],
                    "policy_inputs": compare_hash_rows(left["policy_input_hashes"], right["policy_input_hashes"]),
                    "initial_rgb_equal": sum(fields[f"initial_rgb_{i}"]["equal"] for i in range(20)),
                    "initial_state_equal": sum(fields[f"initial_state_{i}"]["equal"] for i in range(20)),
                    "initial_rng_equal": sum(x["private_rng_state"] == y["private_rng_state"] for x, y in zip(left["initial"], right["initial"])),
                    "unequal_controller_fields": [key for key in fields if key.startswith("initial_controller_") and not fields[key]["equal"]],
                    "unequal_hidden_fields": [key for key in fields if key.startswith("initial_hidden_") and not fields[key]["equal"]],
                    "per_step_max_absolute_difference": per_step, "all_numeric_fields": fields,
                    "left_trace_sha256": left["trace_sha256"], "right_trace_sha256": right["trace_sha256"]}
            atomic_json(output / f"{variant}_comparison.json", comparison)
            comparisons[variant] = {key: value for key, value in comparison.items() if key != "all_numeric_fields"}
            print(json.dumps({"variant": variant, "actions_equal": comparison["actions"]["equal"],
                "states_equal": comparison["states"]["equal"], "initial_rgb_equal": comparison["initial_rgb_equal"]}), flush=True)
        summary = {"status": "passed", "comparisons": comparisons, "completed": completed,
            "task_success_benchmark": False, "test_evaluated": False, "training": False,
            "short_prefixes": 120, "maximum_environment_actions": 3840,
            "limits": "Two short-prefix repeats per setting, one device/container; not full-task determinism or proof of the cause of historical success variation."}
    except Exception as exc:
        summary = {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "completed": completed,
            "comparisons": comparisons, "task_success_benchmark": False, "test_evaluated": False}
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "persistent_artifacts.json", {str(p.relative_to(output)): {"sha256": file_sha256(p), "bytes": p.stat().st_size}
        for p in output.rglob("*.npz")})
    elapsed = time.monotonic() - start
    atomic_json(output / "compute_estimate.json", {"kind": "requested_resource_proxy_not_invoice", "seconds": elapsed,
        "usd_per_second_previously_recorded": .00085992, "estimated_usd": elapsed * .00085992,
        "exclusions": "Image build/startup, storage, egress and unrelated jobs; no RLM ledger changes."})
    atomic_json(output / "progress.json", {"phase": "complete", "status": summary["status"], "updated_at": utc_now()})
    volume.commit()
    return {"summary": summary, "bundle": evidence_bundle(output)}


@app.local_entrypoint()
def main(run_id: str = "replay-prefix-20261020-v2"):
    validate_run_id(run_id)
    destination = ROOT / "experiments/rich_supervision/evidence/modal" / run_id
    destination.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), ROOT / "scripts/rich/diagnose_replay.py", ROOT / "lewam/rich_supervision/replay.py",
               ROOT / "tests/rich_supervision/test_replay.py", ROOT / "experiments/rich_supervision/REPLAY_DIAGNOSTIC_RUN.md"]
    hashes = {}
    for path in sources:
        relative = path.relative_to(ROOT); target = destination / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, target)
        hashes[str(relative)] = file_sha256(path)
    atomic_json(destination / "source_manifest.json", hashes)
    call = run.spawn(run_id)
    atomic_json(destination / "call.json", {"created_at": utc_now(), "app_id": app.app_id, "call_id": call.object_id, "run_id": run_id})
    print(json.dumps({"app_id": app.app_id, "call_id": call.object_id}), flush=True)
    result = call.get(timeout=2100)
    extract_evidence(result["bundle"], destination / "replay_diagnostic")
    print(json.dumps(result["summary"], indent=2))
    if result["summary"]["status"] != "passed": raise RuntimeError("Diagnostic failed; preserve evidence, do not silently retry")
