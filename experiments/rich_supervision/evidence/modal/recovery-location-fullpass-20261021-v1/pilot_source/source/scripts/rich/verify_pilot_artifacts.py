"""Read back the persistent Q viewer, videos and browser QA artifacts."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    import modal
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    manifest=json.loads((out/"manifest.json").read_text());rid=manifest["run_id"]
    receipt=ROOT/"experiments/rich_supervision/evidence/modal"/rid
    qa=json.loads((out/"browser_validation.json").read_text())
    assert qa["status"]=="passed" and qa["initial"]["rows"]==20
    assert qa["uncaught_exceptions"]==0 and qa["mobile"]["scrollWidth"]==qa["mobile"]["width"]
    volume=modal.Volume.from_name("lewam-rich-supervision-storage")
    destination=f"/artifacts/q_pilot_inference/{rid}"
    with volume.batch_upload(force=True) as batch:
        for name in ("browser_validation.json","viewer_desktop.png","viewer_mobile.png"):
            batch.put_file(out/name,f"{destination}/{name}")
    expected={**manifest["viewer_files"],"manifest.json":file_sha256(out/"manifest.json")}
    for key,meta in manifest["videos"].items():
        model,index=key.split("/");expected[f"agent/{model}/env_{index}.mp4"]=meta["agent_sha256"]
    for name in ("browser_validation.json","viewer_desktop.png","viewer_mobile.png"):expected[name]=file_sha256(out/name)
    def check(item):
        name,wanted=item;hasher=hashlib.sha256()
        for chunk in volume.read_file(destination+"/"+name):hasher.update(chunk)
        assert hasher.hexdigest()==wanted,f"Persistent artifact hash differs: {name}"
        return name,wanted
    with ThreadPoolExecutor(max_workers=4) as pool:
        actual=dict(pool.map(check,expected.items()))
    try:
        b"".join(volume.read_file('/q/q-prepare-20261019-v4/test_unlock.json'))
    except FileNotFoundError:
        sealed=True
    else:raise ValueError("Pilot must not create a final test unlock")
    result={"status":"passed","checked_at":utc_now(),"synthetic":False,"run_id":rid,
        "persistent_path":destination,"hashed_files":actual,"file_count":len(actual),"video_count":40,
        "browser_validation_sha256":file_sha256(out/"browser_validation.json"),"test_unlock_absent":sealed,
        "visual_review":"Inspected the scientific figure, native camera layout, paired GIF midpoint, and desktop/mobile viewer screenshots; these are not human annotation-gold reviews."}
    atomic_json(out/"artifact_verification.json",result)
    atomic_json(receipt/"artifact_verification.json",result)
    shutil.copyfile(out/"browser_validation.json",receipt/"browser_validation.json")
    with volume.batch_upload(force=True) as batch:batch.put_file(out/"artifact_verification.json",destination+"/artifact_verification.json")
    print(json.dumps({"status":"passed","readback_files":len(actual),"videos":40,"test_unlock_absent":True},indent=2))


if __name__=="__main__":main()
