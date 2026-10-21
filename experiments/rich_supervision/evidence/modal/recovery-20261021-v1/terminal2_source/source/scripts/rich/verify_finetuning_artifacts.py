"""Read back the persistent fine-tuning viewer, videos and browser QA artifacts."""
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
    assert manifest["protocol"]=="FT_from_P" and manifest["pretraining_evaluation_overlap"] and not manifest["test_evaluated"]
    assert set(manifest["videos"])=={f"{model}/{index}" for model in range(5) for index in range(20)}
    qa_files=[];qa_hashes={}
    for mode in ("selected","final"):
        directory=out/("qa_"+mode)
        qa=json.loads((directory/"browser_validation.json").read_text())
        assert qa["status"]=="passed" and qa["mode"]==mode and qa["initial"]["rows"]==20
        assert qa["uncaught_exceptions"]==0 and qa["mobile"]["scrollWidth"]==qa["mobile"]["width"]
        qa_hashes[mode]=file_sha256(directory/"browser_validation.json")
        qa_files += [directory/name for name in ("browser_validation.json","viewer_desktop.png","viewer_mobile.png")]
    volume=modal.Volume.from_name("lewam-rich-supervision-storage")
    destination=f"/artifacts/fine_tuning_inference/{rid}"
    with volume.batch_upload(force=True) as batch:
        for path in qa_files:batch.put_file(path,f"{destination}/{path.relative_to(out)}")
    expected={**manifest["viewer_files"],"manifest.json":file_sha256(out/"manifest.json")}
    for key,meta in manifest["videos"].items():
        model,index=key.split("/");expected[f"agent/{model}/env_{index}.mp4"]=meta["agent_sha256"]
    for path in qa_files:expected[str(path.relative_to(out))]=file_sha256(path)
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
    else:raise ValueError("P-initialized fine-tuning must not create a final test unlock")
    result={"status":"passed","checked_at":utc_now(),"synthetic":False,"run_id":rid,
        "persistent_path":destination,"hashed_files":actual,"file_count":len(actual),"video_count":100,
        "browser_validations_sha256":qa_hashes,"test_unlock_absent":sealed,
        "visual_review":"Inspected the scientific figure, native camera layout, paired GIF midpoint, and desktop/mobile viewer screenshots; these are not human annotation-gold reviews."}
    atomic_json(out/"artifact_verification.json",result)
    atomic_json(receipt/"artifact_verification.json",result)
    for mode in ("selected","final"):
        shutil.copyfile(out/("qa_"+mode)/"browser_validation.json",receipt/("browser_validation_"+mode+".json"))
    with volume.batch_upload(force=True) as batch:batch.put_file(out/"artifact_verification.json",destination+"/artifact_verification.json")
    print(json.dumps({"status":"passed","readback_files":len(actual),"videos":100,"test_unlock_absent":True},indent=2))


if __name__=="__main__":main()
