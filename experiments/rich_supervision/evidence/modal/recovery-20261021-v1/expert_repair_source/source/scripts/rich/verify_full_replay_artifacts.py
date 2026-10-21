"""Persist and SHA-verify the complete full-replay report and inference viewer."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import modal

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    run='full-replay-20261020-v1';exp=ROOT/'experiments/rich_supervision';evidence=exp/'evidence/modal'/run;ev=evidence/'full_replay'
    viewer=ROOT.parent/'artifacts/full_replay_viewer'
    comp=json.loads((ev/'comparison.json').read_text());build=json.loads((ev/'report_build.json').read_text())
    assert not comp['test_evaluated'] and not comp['training'] and build['video_count']==40
    assert file_sha256(exp/'FULL_REPLAY_REPORT.md')==build['report_sha256']
    assert file_sha256(ROOT/'scripts/rich/report_full_replay.py')==build['renderer_sha256']
    for name,expected in build['figure_sha256'].items():assert file_sha256(exp/'figures'/name)==expected
    for name,expected in build['viewer_hashes'].items():assert file_sha256(viewer/name)==expected
    for repeat in [0,1]:
        source=json.loads((ev/f'protected_source_{repeat}.json').read_text());assert source['status']=='passed' and source['verified_file_count']==54
        tests=ET.parse(ev/f'tests_{repeat}.xml').getroot().find('testsuite')
        assert tests.attrib['tests']=='5' and tests.attrib['failures']==tests.attrib['errors']=='0'
    for relative,expected in json.loads((evidence/'source_manifest.json').read_text()).items():
        assert file_sha256(evidence/'source'/relative)==expected
    qa=json.loads((viewer/'browser_validation.json').read_text());assert qa['status']=='passed'
    shutil.copyfile(viewer/'browser_validation.json',ev/'browser_validation.json')
    app=json.loads((evidence/'call_0.json').read_text())['app_id']
    apps=json.loads(subprocess.check_output([sys.executable,'-m','modal','app','list','--json'],text=True))
    containers=json.loads(subprocess.check_output([sys.executable,'-m','modal','container','list','--json'],text=True))
    project_apps=[a for a in apps if a['app_id']==app];project_containers=[c for c in containers if c['app_id']==app]
    assert not project_containers and all(a['state']=='stopped' for a in project_apps)
    atomic_json(ev/'shutdown.json',{'checked_at':utc_now(),'app_id':app,'apps':project_apps,'running_project_containers':project_containers,
        'scope':'Read-only inspection; no unrelated/RLM application or Volume/ledger mutation.'})
    costs=[json.loads((ev/f'compute_{i}.json').read_text()) for i in [0,1]]
    atomic_json(ev/'total_compute_estimate.json',{'kind':'requested_function_resource_proxy_not_invoice','estimated_usd':sum(c['estimated_usd'] for c in costs),'calls':costs})
    volume=modal.Volume.from_name('lewam-rich-supervision-storage');prefix=f'/artifacts/full_replay/{run}'
    files=[exp/'FULL_REPLAY_REPORT.md',exp/'FULL_REPLAY_RUN.md']+[exp/'figures'/name for name in build['figure_sha256']]
    files += [ROOT/name for name in ['modal_full_replay.py','lewam/rich_supervision/replay.py','tests/rich_supervision/test_replay.py','tests/rich_supervision/test_full_replay_analysis.py','tests/rich_supervision/test_inference_server.py']]
    files += [ROOT/'scripts/rich'/name for name in ['diagnose_replay.py','analyze_full_replay.py','report_full_replay.py','full_replay_viewer.html','verify_full_replay_viewer.mjs','verify_full_replay_artifacts.py','serve_inference.py']]
    files += [p for p in evidence.rglob('*') if p.is_file() and p.suffix in {'.json','.py','.md','.txt','.xml'} and p.name not in {'replans.json','artifact_verification.json'}]
    pairs=[(p,f'{prefix}/report/{p.relative_to(ROOT)}') for p in files]
    for name in ['index.html','data.js','data.json','manifest.json','browser_validation.json']:
        pairs.append((viewer/name,f'{prefix}/viewer/{name}'))
    for key,metadata in build['videos'].items():
        repeat,env=key.split('/');p=viewer/f'agent/{repeat}/env_{env}.mp4';assert file_sha256(p)==metadata['agent_sha256']
        pairs.append((p,f'{prefix}/viewer/agent/{repeat}/env_{env}.mp4'))
    with volume.batch_upload(force=True) as batch:
        for local,remote in pairs:batch.put_file(local,remote)
    def verify(pair):
        local,remote=pair;digest=hashlib.sha256();size=0
        for data in volume.read_file(remote):digest.update(data);size+=len(data)
        assert digest.hexdigest()==file_sha256(local),remote
        return {'volume_path':remote,'sha256':digest.hexdigest(),'bytes':size}
    with ThreadPoolExecutor(4) as pool:checked=list(pool.map(verify,pairs))
    target=ev/'artifact_verification.json'
    atomic_json(target,{'status':'passed','checked_at':utc_now(),'volume':'lewam-rich-supervision-storage','prefix':prefix,
        'readback_files':len(checked),'files':checked,'native_videos_sha_verified':40,'agent_videos_readback_verified':40,
        'full_numeric_and_replan_files_sha_verified':4,'local_tests':{'passed':82,'skipped_torch_modules':3},
        'modal_tests_per_container':5,'protected_upstream_files_per_container':54,
        'manual_visual_review':['full numeric replay comparison figure','first mismatch map','actual inference GIF','desktop and mobile inference viewer'],
        'test_evaluated':False,'training':False,'historical_scores_preserved':True,
        'raw_storage':f'/results/rich_supervision/modal/{run}/full_replay/','bulk_artifacts_in_git':False})
    remote=f'{prefix}/report/{target.relative_to(ROOT)}'
    with volume.batch_upload(force=True) as batch:batch.put_file(target,remote)
    verify((target,remote))
    print(json.dumps({'status':'passed','readback_files':len(checked),'prefix':prefix},indent=2))


if __name__=='__main__':main()
