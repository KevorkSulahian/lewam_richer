"""Validate saved handoff evidence without inference, training, or endpoint access.

Run with Python 3 from any directory. Requires this workspace's preserved source
checkpoints to rehash them. Writes only evidence_index.json beside this script.
"""

import collections
import hashlib
import json
import re
from pathlib import Path


OUTPUT = Path(__file__).resolve().parent
BASE = OUTPUT.parent
REPO = BASE.parents[1]
WORKSPACE = REPO.parent
REPORT = BASE / "REVIEWER_HANDOFF_20261109.md"


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read(relative):
    return json.loads((BASE / relative).read_text())


def main():
    cases = read("new_rich_results/cases.json")
    counts = collections.Counter(
        (bool(case["original"]["success"]), bool(case["rich"]["success"]))
        for case in cases
    )
    assert len(cases) == 16
    assert counts == {(True, True): 9, (False, False): 4, (False, True): 2, (True, False): 1}
    paired = read("new_rich_results/summary.json")
    assert paired["original_rollouts_reused"] == 16
    assert paired["difference"] == (counts[False, True] - counts[True, False]) / len(cases)
    assert paired["paired_interval95"] == [-0.125, 0.25]
    assert paired["exact_mcnemar_p"] == 1.0

    old = read("wsp_current_summary.json")
    retry = read("wsp_retry180_results/summary.json")
    latest = read("wsp_retry180_results/readback.json")
    combined = {
        "llm_launches": old["llm_launches"] + retry["llm_launches"],
        "audited_completed_tool_free_turns": old["audited_completed_tool_free_turns"] + retry["completed_llm_turns"],
        "snapshot_policy_units": old["snapshot_policy_units"] + retry["snapshot_policy_units"],
        "charged_episode_units": old["charged_episode_units"] + retry["rollout_policy_units"],
        "complete_native_episodes": old["completed_native_episodes"] + retry["completed_native_episodes"],
        "partial_native_episodes": old["partial_native_episodes"] + len(retry["partial_episodes"]),
        "simulator_actions": old["simulator_actions"] + latest["simulator_actions"],
        "valid_unchanged_final_submissions": old["valid_final_submissions"] + latest["valid_final_submissions"],
        "incomplete_sessions": old["incomplete_sessions"],
        "never_dispatched_but_charged_episodes": old["charged_episode_units"] - old["completed_native_episodes"] - old["partial_native_episodes"],
        "nonzero_final_submissions": old["nonzero_final_submissions"] + latest["nonzero_final_submissions"],
        "fresh_endpoint_episodes": latest["fresh_endpoint_episodes"],
    }
    assert combined == {
        "llm_launches": 82, "audited_completed_tool_free_turns": 81,
        "snapshot_policy_units": 94, "charged_episode_units": 48,
        "complete_native_episodes": 41, "partial_native_episodes": 4,
        "simulator_actions": 12356, "valid_unchanged_final_submissions": 5,
        "incomplete_sessions": 5, "never_dispatched_but_charged_episodes": 3,
        "nonzero_final_submissions": 0, "fresh_endpoint_episodes": 0,
    }
    analysis = read("wsp_retry180_results/candidate_analysis/summary.json")
    assert len(analysis["rows"]) == 48
    assert len(analysis["native_candidate_pairs"]) == 4
    assert all(pair["original_success"] == pair["edited_success"] for pair in analysis["native_candidate_pairs"])

    inputs = []
    for label, relative, expected in [
        ("original", "artifacts/research_v2/preflight_inputs/lewam_best.pt", "9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae"),
        ("new_fit_rich", "artifacts/research_v2/weight_space_repair_retrain_20261108_v2/lewam_pass5.pt", "8c48940543f57b38673aefd4a44feb296483ddb8a8c0744c91f425f6fa99d7ad"),
        ("model_configuration", "artifacts/research_v2/preflight_inputs/lewam_config.json", "44d2fba95193d31b43d0cf2e43d147e4f7346ae4968a4cee0056e2c7e77a854b"),
    ]:
        path = WORKSPACE / relative
        actual = sha256(path)
        assert actual == expected, (label, actual)
        inputs.append({"label": label, "workspace_path": relative, "sha256": actual, "bytes": path.stat().st_size})

    links = []
    files = {REPORT, Path(__file__).resolve()}
    for label, target in re.findall(r"!?\[([^\]]+)\]\((<[^>]+>|[^)]+)\)", REPORT.read_text()):
        target = target.strip("<>")
        if "://" in target or target.startswith("#"):
            continue
        path = (BASE / target.split("#")[0]).resolve()
        if path == OUTPUT / "evidence_index.json":
            continue  # Indexing its own bytes would create a circular hash.
        assert path.exists(), (label, target)
        links.append({"label": label, "target": target, "exists": True})
        if path.is_file():
            files.add(path)
    files.update(BASE.glob("*_CONTRACT.json"))
    sources = []
    for path in sorted(files):
        scope = "repository" if path.is_relative_to(REPO) else "workspace_outside_repository"
        relative = path.relative_to(REPO if scope == "repository" else WORKSPACE)
        sources.append({"path": str(relative), "scope": scope, "sha256": sha256(path), "bytes": path.stat().st_size})

    index = {
        "report": REPORT.name,
        "evidence_cutoff": "2026-11-09",
        "base_commit": "a97816ac272d348a2f1adc55c284a5f0a443164e",
        "purpose": "Saved-evidence validation and provenance; not an execution contract",
        "combined_wsp_accounting_scope": "Three iterative WSP execution segments only; excludes early offline/diagnosis pilots, training, qualification, timing and Paper 1",
        "combined_wsp_accounting": combined,
        "paired_discovery": {
            "starts": 16, "both_success": 9, "both_failure": 4,
            "rich_only_success": 2, "original_only_success": 1,
            "difference_percentage_points": 6.25,
            "descriptive_interval95_percentage_points": [-12.5, 25.0],
            "exact_mcnemar_p": 1.0,
        },
        "rehash_verified_inputs": inputs,
        "linked_sources_and_historical_contracts": sources,
        "available_external_artifact_roots": [str(path.relative_to(WORKSPACE)) for path in sorted(WORKSPACE.glob("artifacts/research_v2/weight_space_repair*")) if path.is_dir()],
        "external_primary_sources": [
            {"url": url, "accessed": "2026-11-09", "status": "Reviewed primary page; author-reported results, not independently reproduced"}
            for url in ["https://arxiv.org/html/2611.09376v1", "https://cuzyoung.github.io/robotics-weight-editing/en/", "https://github.com/RikiyaT/lm_understand-logs"]
        ],
        "local_link_checks": links,
        "report_creation_activity": {"model_calls": 0, "simulator_actions": 0, "optimizer_updates": 0, "paid_jobs": 0, "test_suite_rerun": False},
        "limits": [
            "Raw arrays, transcripts and videos were not exhaustively re-audited for this report.",
            "Current checkpoint/config bytes, linked-file existence and stated accounting arithmetic were checked.",
            "Bootstrap interval is checked against the retained result, not independently regenerated here.",
            "No fresh experimental outcomes or sealed endpoint labels were opened.",
            "Historical test and process-status claims remain tied to their saved receipts.",
            "Historical authorizations remain consumed.",
        ],
    }
    (OUTPUT / "evidence_index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(json.dumps({"sources_hashed": len(sources), "local_links_checked": len(links), "inputs_rehashed": len(inputs), "wsp_accounting": combined}, indent=2))


if __name__ == "__main__":
    main()
