"""Publish the verified incomplete audit without inventing missing gate results."""
from pathlib import Path
import json
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.replay import array_sha256
from lewam.rich_supervision.rss_mechanism import RUN_ID
from lewam.rich_supervision.rss_study import resource_bound


def audit_development_traces(root):
    directories = sorted(path for path in root.iterdir() if path.is_dir())
    assert len(directories) == 6
    traces = 0
    for directory in directories:
        outcome = json.loads((directory / "outcome.json").read_text())
        assert outcome["status"] == "passed" and outcome["episodes"] == len(outcome["records"]) == 30
        assert directory.name == outcome["case_id"]
        for record in outcome["records"]:
            episode = record["episode_id"]
            path = directory / f"{episode}.npz"
            video = directory / f"{episode}.mp4"
            assert file_sha256(path) == record["trace_sha256"]
            assert file_sha256(video) == record["video_sha256"]
            with np.load(path, allow_pickle=False) as trace:
                states, post = trace["states"], trace["post_states"]
                actions, raw = trace["actions"], trace["raw_actions"]
                success, images = trace["success"], trace["input_rgb_sha256"]
                count = record["steps"]
                assert states.shape == post.shape == (count, 45)
                assert actions.shape == raw.shape == (count, 7)
                assert success.shape == images.shape == (count,)
                assert np.isfinite(states).all() and np.isfinite(post).all()
                assert np.isfinite(actions).all() and np.isfinite(raw).all()
                assert np.array_equal(post[:-1], states[1:])
                assert array_sha256(states[0]) == record["initial"]["state"]
                assert bool(success.any()) == record["success"] and not success[:-1].any()
                assert record["video_frames"] == count + 1
                traces += 1
    return dict(status="passed", directories=len(directories), traces=traces, checks=12 * traces)


def main():
    evidence = ROOT / "experiments/rich_supervision/evidence/modal" / RUN_ID
    trace_audit = audit_development_traces(ROOT.parent / "artifacts/rss_mechanism/development")
    divergence = json.loads((evidence / "divergence.json").read_text())
    v2 = json.loads((ROOT.parent / "artifacts/rss_mechanism/cloud/summary.json").read_text())
    v3 = json.loads((ROOT.parent / "artifacts/rss_mechanism/cloud_v3/summary.json").read_text())
    v2_command = json.loads((ROOT.parent / "artifacts/rss_mechanism/cloud/diagnostic_command.json").read_text())
    v3_command = json.loads((ROOT.parent / "artifacts/rss_mechanism/cloud_v3/diagnostic_command.json").read_text())
    completion_root = ROOT.parent / "artifacts/rss_mechanism_completion"
    v4 = json.loads((completion_root / "summary.json").read_text())
    v4_command = json.loads((completion_root / "diagnostic_command.json").read_text())
    finish_root = ROOT.parent / "artifacts/rss_mechanism_finish"
    v5 = json.loads((finish_root / "summary.json").read_text())
    v5_command = json.loads((finish_root / "diagnostic_command.json").read_text())
    finish_v2_root = ROOT.parent / "artifacts/rss_mechanism_finish_v2"
    v6 = json.loads((finish_v2_root / "summary.json").read_text())
    v6_command = json.loads((finish_v2_root / "diagnostic_command.json").read_text())
    finish_v3_evidence = ROOT / "experiments/rich_supervision/evidence/modal/rss-mechanism-finish-20261026-v3"
    v7 = json.loads((finish_v3_evidence / "readback.json").read_text())
    v7_result = json.loads((finish_v3_evidence / "call_result.json").read_text())
    assert v7["status"] == v7_result["status"] == "remote_error_no_retry"
    assert v7["cloud_result"] == v7_result
    assert v7["files"] == [] and v7["active_own_containers"] == 0
    assert v7["app_states"] == {"ap-S5hpCiWSyYhN19FJ4ftaVO": "APP_STATE_STOPPED"}
    assert v7["submitted_call_id"] == "fc-01M5WHC2B1T895W676VZWAKTW8"
    assert v2["status"] == v3["status"] == v4["status"] == v5["status"] == v6["status"] == "failed_no_retry"
    assert "same device" in v2["error"] and "CUBLAS_WORKSPACE_CONFIG" in v3["error"]
    assert "expected Tensor" in v4["error"] and not (completion_root / "diagnostic/preflight.json").exists()
    assert "outcome.json" in v5["error"] and "FileNotFoundError" in v5["error"]
    assert not (finish_root / "diagnostic/preflight.json").exists()
    assert "development_000" in v6["error"] and "KeyError" in v6["error"]
    assert not (finish_v2_root / "diagnostic/preflight.json").exists()
    assert divergence["attempts"] == 60 and divergence["new_simulator_actions"] == 0
    for base in (ROOT.parent / "artifacts/rss_mechanism/cloud", ROOT.parent / "artifacts/rss_mechanism/cloud_v3", completion_root, finish_root, finish_v2_root):
        assert not (base / "diagnostic/readout_audit.json").exists()
        assert not (base / "diagnostic/gradients.json").exists()
        assert not (base / "diagnostic/development_stages.json").exists()
    commands = (v2_command, v3_command, v4_command, v5_command, v6_command)
    seconds = sum(command["elapsed_seconds"] for command in commands)
    assert abs(seconds - 150.256403735) < 1e-9
    groups = divergence["groups"]
    thresholds = {}
    for threshold in ("0.05", "0.1", "0.2"):
        values = [row["first_sustained_divergence"][threshold] for row in divergence["records"]]
        detected = [value for value in values if value is not None]
        thresholds[threshold] = dict(detected=len(detected), median_step=float(np.median(detected)))
    table = "\n".join(f"| {group} | {row['attempts']} | {row['mean_action_rms_difference']:.3f} | {row['median_primary_divergence_step']} |"
                      for group, row in groups.items())
    threshold_table = "\n".join(f"| {threshold} | {row['detected']}/60 | {row['median_step']:.1f} |"
                                for threshold, row in thresholds.items())
    report = f"""# RSS mechanism audit — stopped incomplete

**Status:** the saved-development behavior analysis is complete; the corrective readout, matched-gradient and saved-state physical-stage diagnostics did not complete. The learnability gate is **unmeasured**, not passed or failed. No variant fit or rollout was launched.

## What is wrong with the project?

The completed policy study gives a reliable negative result: frozen **82%**, ordinary continuation **80%**, primary D **75%** on locked confirmation. D's paired 95% interval was −15.7 to +1.3 points and its +5-point target was not met. No continued arm beat frozen on average. These are historical results, not inputs to this mechanism audit.

The new saved-trace analysis rules out one overly simple explanation: **training did change the policy's executed actions substantially**. It did not produce reliably useful behavior. Among 60 matched seed-7 development attempts, D gained five frozen failures, lost two frozen successes, both succeeded in 42, and both failed in 11. Ordinary continuation's mean normalized action RMS difference was {divergence['ordinary_context']['mean_action_rms_difference']:.3f}.

| Outcome group | Attempts | Mean normalized action RMS difference | Median first sustained divergence step |
|---|---:|---:|---:|
{table}

| Normalized RMS threshold | Detected | Median first step |
|---|---:|---:|
{threshold_table}

![Saved behavior divergence](figures/rss_mechanism_divergence.png)

These are descriptive associations. Noise is verified per episode/replan, but later flow draws may differ after behavior changes. Physical-stage reconstruction was not completed, so this analysis does not identify the exact failing task phase or establish causation.

## Interpretation

1. **Better corrections are not automatically better policy training.** Progress-preserving teacher completion and human preference did not translate into a frozen-policy improvement. Success-filtered controller data may still be too narrow, too easy, or insufficiently aligned with robust closed-loop recovery.
2. **Preservation limits damage but does not create new capability.** In the historical study, D scored above B and C above A, yet all remained below frozen on average. This supports preservation as damage control, not as an improvement mechanism.
3. **The corrective data/evaluation overlap limits the conclusion.** The audit population is 131 jointly successful cases over 93 original TRAIN initializations; the source was pretrained on that pool. It does not establish broad recovery generalization.
4. **A broad repeat fit is not justified.** The right unresolved questions are whether visual histories support the teacher's corrective phase/action and whether ordinary and corrective gradients conflict. Those gates remain unmeasured; this report cannot claim that the teacher is unlearnable or that gradients are the cause.
5. **Our diagnostic engineering was insufficiently preflighted.** Five executed attempts failed before the full scientific path completed. The fifth found the corrected rollout directory and constructed the simulator, but incorrectly restored a fresh evaluation initialization from the source demonstration HDF5. A separate v7 submission then failed before invocation because the Modal runner was not detached. These are process failures, separate from the model result.

## Attempt ledger and spending decision

- v1 `fc-01M5T6V7EE0AKASE9PGNP63KBP`: terminated before Modal task assignment or invocation; app stopped.
- v2 `fc-01M5T73KEC7VFC73GTVEK9RBBH`: CPU/GPU image-normalization mismatch; {v2_command['elapsed_seconds']:.2f} seconds; app stopped, six files read back.
- v3 `fc-01M5TN8NE7HXJ200936SSGK5EB`: passed the repaired device path, then deterministic CUDA required `CUBLAS_WORKSPACE_CONFIG`; {v3_command['elapsed_seconds']:.2f} seconds; app stopped, six files read back.
- v4 `fc-01M5TNQ98BRXPGXWT6YERY1J2R`: visual encoding and fixed-noise prediction passed, then native loader `(batch, metadata)` pairs were treated as tensors; {v4_command['elapsed_seconds']:.2f} seconds; app stopped, six files read back. Matched backward, saved-state restoration and full extraction did not run.
- v5 `fc-01M5W56N7C75B21ZAFGXFAYH45`: loader correction and matched ordinary/corrective backward passed, then saved-state preflight failed on missing `development_frozen_p0_n8107001/outcome.json`; {v5_command['elapsed_seconds']:.2f} seconds; app stopped, six files read back. No preflight receipt or full extraction was produced.
- v6 `fc-01M5W6NJG35VF3B4EN8YN889SK` / app `ap-O8blYyatsOKyCOOMFzEHdg`: the corrected `evaluations` path worked and the simulator was constructed, but `development_000` was incorrectly looked up in the source demonstration HDF5, raising `KeyError`; {v6_command['elapsed_seconds']:.9f} seconds; exact app stopped, six files read back. Fresh initializations are simulator states saved under `fresh-evaluation-v2`, not demonstration IDs. No preflight receipt or scientific diagnostic artifact was produced.
- v7 `fc-01M5WHC2B1T895W676VZWAKTW8` / app `ap-S5hpCiWSyYhN19FJ4ftaVO`: non-detached `modal run modal_rss_mechanism_finish_v3.py` ended with blank `RemoteError` after Modal reported local-entrypoint completion and runner termination. No invocation or diagnostic/model computation occurred. Verified readback has zero files; exact app is stopped with zero owned active containers. No command duration is added.

The five executed diagnostic commands total {seconds:.9f} seconds. Their measured-duration requested-resource proxy is **${resource_bound(seconds, gpu=True, startup=0):.4f}**, excluding separate startup and **not an invoice**. No actual spending total is inferred. The v7 pre-invocation failure contributes no diagnostic command time or spending estimate; its requested-resource estimate was $3.611664 within its separate $5 cap.

The finish-v3 one-run/no-retry authorization is consumed. **No corrective readout gate, matched-gradient result, new fit, simulator action, rollout, confirmation/TEST selection, checkpoint promotion or RLM change occurred. No pilot was authorized or launched.** The loader-pair correction passed its native forward/backward check in v5, but the complete native preflight has never passed. The rollout-root and restoration repairs have never run natively; the finish-v3 infrastructure failure adds no scientific evidence and does not change the unmeasured gate. Any future run needs new explicit scope and spend-cap authorization and detached submission; no further run is authorized.

## Evidence

- Machine-readable divergence: `evidence/modal/{RUN_ID}/divergence.json`; downloaded traces and normalization under `artifacts/rss_mechanism/development/`.
- v1 failure: `prelaunch_failure.json`; v2/v3 calls, results, shutdowns and readbacks in `evidence/modal/{RUN_ID}/`; v4 receipts in `evidence/modal/rss-mechanism-completion-20261026-v1/`; v5 receipts in `evidence/modal/rss-mechanism-finish-20261026-v1/`, including `readback.json`, `shutdown.json` and `development_path_audit.json`; v6 receipts in `evidence/modal/rss-mechanism-finish-20261026-v2/`; v7 zero-artifact readback and exact-app shutdown in `evidence/modal/rss-mechanism-finish-20261026-v3/`.
- Raw failed-run logs and receipts: `artifacts/rss_mechanism/cloud/`, `artifacts/rss_mechanism/cloud_v3/`, `artifacts/rss_mechanism_completion/`, `artifacts/rss_mechanism_finish/`, `artifacts/rss_mechanism_finish_v2/` and `artifacts/rss_mechanism_finish_v3_driver.log`; persistent source is the dedicated `lewam-rich-supervision-storage` Volume under `/results/rich_supervision/modal/`.
- `preflight.json`, `readout_audit.json`, `gradients.json` and `development_stages.json` are absent by verified inspection. Their absence is not evidence for either hypothesis.
- Local verification: 222 rich-supervision tests passed, 8 skipped, including loader-pair, rollout-path, manifest linkage, exact reset/restore, missing-output readback handling, detached-submission/consumed-scope guards, and a 180-case synthetic end-to-end stage reconstruction. An independent audit of all {trace_audit['traces']} real saved traces and videos passed {trace_audit['checks']} integrity/transition/outcome checks. Native Torch/MuJoCo execution is unavailable locally, so these checks do not substitute for the missing native GPU end-to-end preflight.

Generated {utc_now()} from verified saved evidence.
"""
    destination = ROOT / "experiments/rich_supervision/RSS_MECHANISM_REPORT.md"
    destination.write_text(report)
    completion_evidence = ROOT / "experiments/rich_supervision/evidence/modal/rss-mechanism-completion-20261026-v1"
    finish_evidence = ROOT / "experiments/rich_supervision/evidence/modal/rss-mechanism-finish-20261026-v1"
    finish_v2_evidence = ROOT / "experiments/rich_supervision/evidence/modal/rss-mechanism-finish-20261026-v2"
    verification = dict(status="incomplete_audit_report_verified", run_id=RUN_ID, created_at=utc_now(),
        readout_gate="unmeasured", new_policy_fits=0, new_rollouts=0, policy_optimizer_updates=0,
        simulator_actions=0, conditional_pilot_allowance_used=False,
        threshold_sensitivity=thresholds, diagnostic_command_seconds=seconds,
        resource_proxy_not_invoice=resource_bound(seconds, gpu=True, startup=0),
        development_trace_audit=trace_audit, local_tests=dict(passed=222, skipped=8),
        diagnostic_source_sha256=file_sha256(ROOT / "scripts/rich/diagnose_rss_mechanism.py"),
        report_sha256=file_sha256(destination), divergence_sha256=file_sha256(evidence / "divergence.json"),
        development_path_audit_sha256=file_sha256(finish_evidence / "development_path_audit.json"),
        readbacks={name: file_sha256(path) for name, path in (
            ("diagnostic_readback.json", evidence / "diagnostic_readback.json"),
            ("diagnostic_readback_v3.json", evidence / "diagnostic_readback_v3.json"),
            ("completion_readback.json", completion_evidence / "readback.json"),
            ("finish_readback.json", finish_evidence / "readback.json"),
            ("finish_v2_readback.json", finish_v2_evidence / "readback.json"),
            ("finish_v3_readback.json", finish_v3_evidence / "readback.json"))},
        shutdowns={name: file_sha256(path) for name, path in (
            ("diagnostic_shutdown.json", evidence / "diagnostic_shutdown.json"),
            ("diagnostic_shutdown_v3.json", evidence / "diagnostic_shutdown_v3.json"),
            ("completion_shutdown.json", completion_evidence / "shutdown.json"),
            ("finish_shutdown.json", finish_evidence / "shutdown.json"),
            ("finish_v2_shutdown.json", finish_v2_evidence / "shutdown.json"),
            ("finish_v3_shutdown.json", finish_v3_evidence / "shutdown.json"))})
    atomic_json(evidence / "incomplete_report_verification.json", verification)
    print(json.dumps(verification), flush=True)


if __name__ == "__main__":
    main()
