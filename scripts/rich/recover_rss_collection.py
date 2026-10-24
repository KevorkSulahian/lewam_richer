"""Audit preserved214 cases, prove reference compatibility, execute only remaining26."""
from pathlib import Path
import argparse,json,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.rss_study import output_root
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.rss_reference import reference
from lewam.rich_supervision.square import DATASET_SHA256


def main():
    import h5py
    from lewam.rich_supervision.square_runtime import SquareRuntime
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True)
    p.add_argument('--contract',type=Path,required=True);a=p.parse_args();tick=time.monotonic()
    root=output_root(a.storage);collection=root/'collection-v1';out=root/'recovery-v1';out.mkdir(parents=True,exist_ok=True)
    spec=json.loads(a.contract.read_text());assert spec['completed_cases']==214 and spec['remaining_cases']==26
    assert not (out/'preflight.json').exists(),'Never repeat recovery after an ambiguous submission'
    assert file_sha256(collection/'records.json')==spec['prior_records_sha256']
    old=json.loads((collection/'records.json').read_text());assert len(old)==214
    planned=json.loads((collection/'invocation.json').read_text());episodes=planned['episodes']
    expected=[f'{e}_t{t}_s{s}' for e in episodes for t,s in planned['cases']]
    assert [r['takeover_id'] for r in old]==expected[:214]
    for key in expected[214:]:assert not (collection/(key+'_started.json')).exists(),'Unknown partial attempt'
    for name in ('records.json','noise_trace.json','status.json','execution_command.json','invocation.json','execution.log'):
        src=collection/name
        if src.exists():shutil.copyfile(src,out/('preserved_'+name))
    immutable={}
    def retain(path,expected_sha=None):
        path=Path(path);assert path.resolve().is_relative_to(collection.resolve())
        sha=file_sha256(path)
        if expected_sha is not None:assert sha==expected_sha
        immutable[str(path.relative_to(collection))]=sha
    for row in old:
        if row.get('prefix_sha256'):retain(collection/(row['takeover_id']+'_prefix.npz'),row['prefix_sha256'])
        for item in row['pair']:
            path=Path(item['path']);retain(path,item['trace_sha256']);retain(path.with_suffix('.mp4'),item['video_sha256']);retain(path.with_suffix('.json'))
    checks=[];source=a.storage/'datasets/square/ph/demo_v15.hdf5';assert file_sha256(source)==DATASET_SHA256
    with h5py.File(source,'r') as h:
        runtime=SquareRuntime(json.loads(h['data'].attrs['env_args']))
        try:
            for episode in sorted({r['episode_id'] for r in old}):
                path=collection/(episode+'_reference.npz');retain(path)
                new,_,_=reference(runtime,h['data'][episode]);maximum=0.
                with np.load(path) as saved:
                    assert set(saved.files)==set(new)
                    for key in saved.files:
                        difference=float(np.max(np.abs(np.asarray(saved[key])-np.asarray(new[key]))))
                        maximum=max(maximum,difference)
                        if key.endswith('_index'):assert difference==0
                        else:assert difference<=1e-12
                checks.append(dict(episode_id=episode,reference_sha256=immutable[path.name],maximum_pose_difference=maximum))
                if len(checks)%20==0:print(json.dumps(dict(reference_checks=len(checks),seconds=time.monotonic()-tick)),flush=True)
        finally:runtime.close()
    atomic_json(out/'immutable_files.json',immutable);atomic_json(out/'reference_parity.json',checks)
    preflight=dict(status='passed',completed_cases=214,remaining_cases=26,prior_records_sha256=spec['prior_records_sha256'],
        references_verified=len(checks),immutable_files=len(immutable),new_reference_helper_sha256=file_sha256(ROOT/'lewam/rich_supervision/rss_reference.py'),
        prior_policy_rollouts_repeated=0,created_at=utc_now())
    atomic_json(out/'preflight.json',preflight)
    remaining=3450-(time.monotonic()-tick);assert remaining>900,'Reference audit exhausted the remaining-case reservation'
    subprocess.run([sys.executable,'scripts/rich/collect_rss_corrections.py','--storage',str(a.storage),
        '--resume-contract',str(out/'preflight.json')],cwd=ROOT,check=True,timeout=remaining)
    merged=json.loads((collection/'records.json').read_text());assert len(merged)==240 and merged[:214]==old
    prior_noise=json.loads((out/'preserved_noise_trace.json').read_text())
    final_noise=json.loads((collection/'noise_trace.json').read_text())
    assert final_noise[:len(prior_noise)]==prior_noise,'Previously recorded action-flow draws changed'
    assert [r['takeover_id'] for r in merged]==expected
    for name,sha in immutable.items():assert file_sha256(collection/name)==sha,'Preserved artifact changed: '+name
    gate=json.loads((collection/'gate.json').read_text());assert gate['passed']
    atomic_json(out/'summary.json',dict(status='passed',old_cases_preserved=214,new_planned_cases=26,total_cases=240,
        prior_policy_rollouts_repeated=0,references_verified=len(checks),immutable_files_reverified=len(immutable),
        final_records_sha256=file_sha256(collection/'records.json'),source_gate=gate,seconds=time.monotonic()-tick,
        original_collection_status='failed_preserved',recovery_supersedes_failure=True,test_access=False,policy_fitting_submitted=False))


if __name__=='__main__':main()
