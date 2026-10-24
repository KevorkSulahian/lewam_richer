"""Verify all existing training checkpoints; preserve only the failed pre-action slot."""
from pathlib import Path
import os
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.rss_study import output_root,RUN_ID
from lewam.rich_supervision.rss_fitting import EVALUATION_DIR
from lewam.rich_supervision.rss_pipeline import development_jobs
from lewam.rich_supervision.rss_evaluation_recovery import REPAIR_DIR,require_renderer,archive_unscored_directory
from lewam.rich_supervision.rss_gates import require_fitting
from lewam.rich_supervision.square_corrections import SOURCE_SHA,CONFIG_SHA
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True);a=p.parse_args()
    root=output_root(a.storage);out=root/REPAIR_DIR/'recovery';out.mkdir(parents=True,exist_ok=False)
    fresh_sha=require_fitting(a.storage)
    # No simulator is imported here; check the required evaluation backend's proof.
    os.environ['MUJOCO_GL']='egl';os.environ['PYOPENGL_PLATFORM']='egl'
    renderer_sha=require_renderer(a.storage)
    old=json.loads((root/'development-controller-v1/summary.json').read_text());assert old['status']=='failed' and old['next_call_id'] is None
    failed=json.loads((root/'study-stages/dev_eval_frozen/status.json').read_text())
    assert failed['status']=='failed' and 'initial_rgb_sha256' in failed['error'] and 'line 62' in failed['error']
    expected='development_frozen_p0_n8107001';evaluations=root/'evaluations'
    assert {p.name for p in evaluations.iterdir()}=={expected},'Unexpected evaluation attempts'
    before={};summaries=[]
    for job in development_jobs():
        directory=root/'fits'/job['key'];summary=json.loads((directory/'summary.json').read_text())
        assert summary['status']=='passed' and summary['passes']==10 and summary['updates']==3580
        assert summary['source_sha256']==SOURCE_SHA and summary['config_sha256']==CONFIG_SHA
        assert summary['evaluation_manifest_sha256']==fresh_sha
        checkpoint=a.storage/'checkpoints'/('rss_'+RUN_ID)/job['key']
        assert file_sha256(checkpoint/'lewam_config.json')==CONFIG_SHA
        for passes in (2,5,10):assert file_sha256(checkpoint/f'pass_{passes}.pt')==summary['checkpoints'][str(passes)]
        for path in list(directory.rglob('*'))+list(checkpoint.rglob('*')):
            if path.is_file():before[str(path.relative_to(a.storage))]=dict(sha256=file_sha256(path),bytes=path.stat().st_size)
        summaries.append(summary)
    assert len({s['initial_state_sha256'] for s in summaries})==1
    assert all(s['order_hashes']==summaries[0]['order_hashes'] for s in summaries)
    fresh=root/EVALUATION_DIR
    for path in fresh.rglob('*'):
        if path.is_file():before[str(path.relative_to(a.storage))]=dict(sha256=file_sha256(path),bytes=path.stat().st_size)
    atomic_json(out/'immutable_artifacts.json',before)
    original_invocation=json.loads((evaluations/expected/'invocation.json').read_text());assert original_invocation['checkpoint_sha256']==SOURCE_SHA
    archive=archive_unscored_directory(evaluations/expected,out/'failed-pre-action-evaluation'/expected,expected)
    atomic_json(out/'failed_slot_archive.json',archive)
    # Read all immutable artifacts again after the sole directory move.
    for name,entry in before.items():assert file_sha256(a.storage/name)==entry['sha256'],name
    record=dict(status='passed',completed_at=utc_now(),reused_fits=8,reused_pass_checkpoints=24,
        source_initial_state_sha256=summaries[0]['initial_state_sha256'],evaluation_manifest_sha256=fresh_sha,
        renderer_validation_sha256=renderer_sha,immutable_artifacts_sha256=file_sha256(out/'immutable_artifacts.json'),
        archived_failed_slot_sha256=file_sha256(out/'failed_slot_archive.json'),optimizer_updates=0,policy_inference_calls=0,
        scored_attempts_repeated=0,physical_initializations_changed=False,initial_rgb_hashes_changed=False,
        correction_data_changed=False,confirmation_opened=False)
    atomic_json(out/'completion.json',record);print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':main()
