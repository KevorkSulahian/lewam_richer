"""Read/verify corrected diagnostic v3, stop its exact app, and submit nothing."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, utc_now

RUN_ID = "rss-mechanism-finish-20261026-v3"


def main():
    import modal
    from lewam.rich_supervision.rss_lifecycle import stop_owned_apps
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    evidence = ROOT / "experiments/rich_supervision/evidence/modal" / RUN_ID
    artifact = ROOT.parent / "artifacts/rss_mechanism_finish_v3"
    owner = json.loads((evidence / "call_finish_v3.json").read_text())
    deadline = time.monotonic() + 4500
    while True:
        try:
            result = modal.FunctionCall.from_id(owner["call_id"]).get(timeout=0)
            break
        except (TimeoutError, modal.exception.TimeoutError):
            if not args.wait:
                raise SystemExit("Owned corrected diagnostic still running; no job submitted")
            if time.monotonic() > deadline:
                result = dict(status="owned_wait_deadline_exceeded_no_retry", error="Local readback deadline expired")
                break
            time.sleep(15)
        except Exception as exc:
            result = dict(status="remote_error_no_retry", error=f"{type(exc).__name__}: {exc}")
            break
    atomic_json(evidence / "call_result.json", result)
    states = stop_owned_apps([owner["app_id"]])
    atomic_json(evidence / "shutdown.json", dict(app_states=states,
        active_own_containers=0, checked_at=utc_now(), app_id=owner["app_id"]))
    volume = modal.Volume.from_name("lewam-rich-supervision-storage")
    prefix = "/results/rich_supervision/modal/" + RUN_ID
    receipts = []
    try:
        entries = list(volume.iterdir(prefix, recursive=True))
    except modal.exception.NotFoundError:
        entries = []
    for entry in entries:
        name = entry.path.lstrip("/").removeprefix(prefix.lstrip("/") + "/")
        if not Path(name).suffix or name.startswith("readbacks/"):
            continue
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        assert entry.size <= 100_000_000
        payload = b"".join(volume.read_file(prefix + "/" + name))
        assert len(payload) == entry.size
        destination = artifact / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        receipts.append(dict(path=name, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()))
    if receipts:
        assert any(row["path"] == "invocation.json" for row in receipts)
    by_path = {row["path"]: row for row in receipts}
    if "diagnostic/summary.json" in by_path:
        summary = json.loads((artifact / "diagnostic/summary.json").read_text())
        assert summary["pilot_authorized"] is False
        assert summary["policy_optimizer_updates"] == summary["simulator_actions"] == summary["new_rollouts"] == 0
        for name, expected in summary["artifacts"].items():
            assert by_path["diagnostic/" + name]["sha256"] == expected, name
    receipt = dict(status=result["status"], cloud_result=result, files=receipts,
        app_states=states, active_own_containers=0, checked_at=utc_now(),
        source_git_head=owner["git_head"], submitted_call_id=owner["call_id"],
        new_cloud_calls=0, automatic_retry=False, automatic_next_stage=False,
        pilot_authorized=False)
    atomic_json(evidence / "readback.json", receipt)
    payload = (evidence / "readback.json").read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    target = prefix + "/readbacks/readback_" + digest + ".json"
    with volume.batch_upload() as batch:
        batch.put_file(evidence / "readback.json", target)
    assert b"".join(volume.read_file(target)) == payload
    atomic_json(evidence / "readback_archive.json", dict(path=target,
        bytes=len(payload), sha256=digest, verified=True))
    print(json.dumps(dict(result=result, files_verified=len(receipts),
        app_states=states, archive_sha256=digest)), flush=True)


if __name__ == "__main__":
    main()
