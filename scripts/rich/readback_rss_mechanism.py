"""Read/verify one owned mechanism call, stop its exact app; submit no compute."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, utc_now
from lewam.rich_supervision.rss_mechanism import RUN_ID


def main():
    import modal
    from lewam.rich_supervision.rss_lifecycle import stop_owned_apps
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", default="call_diagnostic_v2.json")
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    evidence = ROOT / "experiments/rich_supervision/evidence/modal" / RUN_ID
    owner = json.loads((evidence / args.receipt).read_text())
    suffix = Path(args.receipt).stem.removeprefix("call_diagnostic_")
    artifact = ROOT.parent / "artifacts/rss_mechanism" / ("cloud" if suffix == "v2" else "cloud_" + suffix)
    def receipt_path(name):
        path = evidence / name
        return path if suffix == "v2" else path.with_name(path.stem + "_" + suffix + path.suffix)
    deadline = time.monotonic() + 4500
    while True:
        try:
            result = modal.FunctionCall.from_id(owner["call_id"]).get(timeout=0)
            break
        except (TimeoutError, modal.exception.TimeoutError):
            if not args.wait:
                raise SystemExit("Owned diagnostic still running; no job submitted")
            if time.monotonic() > deadline:
                result = dict(status="owned_wait_deadline_exceeded_no_retry")
                break
            time.sleep(15)
        except Exception as exc:
            result = dict(status="remote_error_no_retry", error=f"{type(exc).__name__}: {exc}")
            break
    atomic_json(receipt_path("call_result_" + suffix + ".json"), result)
    states = stop_owned_apps([owner["app_id"]])
    atomic_json(receipt_path("diagnostic_shutdown.json"), dict(app_states=states,
        active_own_containers=0, checked_at=utc_now(), app_id=owner["app_id"]))
    volume = modal.Volume.from_name("lewam-rich-supervision-storage")
    prefix = "/results/rich_supervision/modal/" + RUN_ID
    if owner.get("attempt"):
        prefix += "/" + owner["attempt"]
    receipts = []
    for entry in volume.iterdir(prefix, recursive=True):
        name = entry.path.lstrip("/").removeprefix(prefix.lstrip("/") + "/")
        if not Path(name).suffix or name.startswith("readbacks/"):
            continue
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        assert entry.size <= 100_000_000, "Unexpected large diagnostic artifact"
        payload = b"".join(volume.read_file(prefix + "/" + name))
        assert len(payload) == entry.size
        destination = artifact / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        receipts.append(dict(path=name, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()))
    assert any(row["path"] == "invocation.json" for row in receipts)
    by_path = {row["path"]: row for row in receipts}
    if "diagnostic/summary.json" in by_path:
        summary = json.loads((artifact / "diagnostic/summary.json").read_text())
        for name, expected in summary["artifacts"].items():
            assert by_path["diagnostic/" + name]["sha256"] == expected, name
    receipt = dict(status=result["status"], cloud_result=result, files=receipts,
        app_states=states, active_own_containers=0, checked_at=utc_now(),
        source_git_head=owner["git_head"], submitted_call_id=owner["call_id"],
        new_cloud_calls=0, automatic_retry=False, automatic_next_stage=False)
    atomic_json(receipt_path("diagnostic_readback.json"), receipt)
    payload = receipt_path("diagnostic_readback.json").read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    target = prefix + "/readbacks/readback_" + digest + ".json"
    with volume.batch_upload() as batch:
        batch.put_file(receipt_path("diagnostic_readback.json"), target)
    assert b"".join(volume.read_file(target)) == payload
    atomic_json(receipt_path("diagnostic_readback_archive.json"), dict(path=target,
        bytes=len(payload), sha256=digest, verified=True))
    print(json.dumps(dict(result=result, files_verified=len(receipts),
        app_states=states, archive_sha256=digest)), flush=True)


if __name__ == "__main__":
    main()
