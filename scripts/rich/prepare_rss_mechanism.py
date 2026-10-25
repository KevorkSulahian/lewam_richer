"""Download and hash only saved RSS development artifacts; submit no compute."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.rss_fitting import DEVELOPMENT_NOISE
from lewam.rich_supervision.rss_mechanism import RUN_ID
from lewam.rich_supervision.rss_study import RUN_ID as SOURCE_RUN_ID
from lewam.rich_supervision.square import RUN_ID as SQUARE_RUN_ID
from lewam.rich_supervision.square_corrections import SOURCE_SHA


CASES = (("frozen", 0), ("ordinary_s7_w0", 5), ("D_s7_w5", 5))


def main():
    import modal

    evidence = ROOT / "experiments/rich_supervision/evidence/modal" / SOURCE_RUN_ID
    output = ROOT.parent / "artifacts/rss_mechanism/development"
    output.mkdir(parents=True, exist_ok=True)
    volume = modal.Volume.from_name("lewam-rich-supervision-storage")
    remote = "/results/rich_supervision/modal/" + SOURCE_RUN_ID
    tasks = []
    outcomes = {}
    for key, passes in CASES:
        for noise in DEVELOPMENT_NOISE:
            case = f"development_{key}_p{passes}_n{noise}"
            relative = f"evaluations/{case}"
            outcome_path = output / case / "outcome.json"
            tasks.append((f"{remote}/{relative}/outcome.json", outcome_path, None))
            outcome = json.loads(b"".join(volume.read_file(f"{remote}/{relative}/outcome.json")))
            assert outcome["status"] == "passed" and outcome["partition"] == "development"
            assert outcome["fit_key"] == key and outcome["passes"] == passes and outcome["flow_seed"] == noise
            assert len(outcome["records"]) == 30 and outcome["new_training_updates"] == 0
            expected = SOURCE_SHA if key == "frozen" else json.loads((evidence / "fits" / key / "summary.json").read_text())["checkpoints"][str(passes)]
            assert outcome["checkpoint_sha256"] == expected
            outcomes[case] = outcome
            tasks.append((f"{remote}/{relative}/noise_trace.json", output / case / "noise_trace.json", outcome["noise_sha256"]))
            for record in outcome["records"]:
                episode = record["episode_id"]
                tasks.append((f"{remote}/{relative}/{episode}.npz", output / case / f"{episode}.npz", record["trace_sha256"]))
                tasks.append((f"{remote}/{relative}/{episode}.mp4", output / case / f"{episode}.mp4", record["video_sha256"]))
    stats_remote = f"/square/{SQUARE_RUN_ID}/prepared_v2/action_statistics.json"
    stats_sha = json.loads((evidence / "preparation-v1/manifest.json").read_text())["source_statistics_sha256"]
    tasks.append((stats_remote, ROOT.parent / "artifacts/rss_mechanism/action_statistics.json", stats_sha))

    def download(task):
        source, path, expected = task
        if path.exists() and (expected is None or file_sha256(path) == expected):
            return {"path": str(path.relative_to(ROOT.parent)), "sha256": file_sha256(path), "bytes": path.stat().st_size, "reused": True}
        payload = b"".join(volume.read_file(source))
        actual = hashlib.sha256(payload).hexdigest()
        assert expected is None or actual == expected, source
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_bytes(payload)
        temporary.replace(path)
        return {"path": str(path.relative_to(ROOT.parent)), "sha256": actual, "bytes": len(payload), "reused": False}

    completed = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(download, task) for task in tasks]
        for future in as_completed(futures):
            completed.append(future.result())
            if len(completed) % 50 == 0:
                print(json.dumps({"downloaded_or_verified": len(completed), "total": len(tasks)}), flush=True)
    receipt = {"status": "saved_development_artifacts_verified", "run_id": RUN_ID,
        "source_run_id": SOURCE_RUN_ID, "created_at": utc_now(), "new_cloud_calls": 0,
        "new_policy_rollouts": 0, "cases": [f"development_{key}_p{passes}_n{noise}" for key, passes in CASES for noise in DEVELOPMENT_NOISE],
        "files": sorted(completed, key=lambda r: r["path"]),
        "outcome_sha256": {case: file_sha256(output / case / "outcome.json") for case in outcomes}}
    atomic_json(ROOT.parent / "artifacts/rss_mechanism/development_download.json", receipt)
    print(json.dumps({"status": receipt["status"], "files": len(completed)}), flush=True)


if __name__ == "__main__":
    main()
