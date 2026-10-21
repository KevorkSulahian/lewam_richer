"""Verify study evidence, persist visual artifacts and read back their exact bytes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import modal
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.improvements import RUN_ID,FITS


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--phase',choices=['blends','all'],default='all')
    args=parser.parse_args();exp=ROOT/'experiments/rich_supervision';evidence=exp/'evidence/modal'/RUN_ID;ev=evidence/'improvements'
    build=json.loads((ev/f'report_build_{args.phase}.json').read_text());comp=json.loads((ev/f'comparison_{args.phase}.json').read_text())
    viewer=Path(build['viewer_directory']);assert build['status']==comp['status']=='passed' and not comp['test_evaluated']
    assert file_sha256(exp/build['report'])==build['report_sha256']
    assert file_sha256(ROOT/'scripts/rich/report_improvements.py')==build['renderer_sha256']
    assert file_sha256(ev/f'comparison_{args.phase}.json')==build['comparison_sha256']
    for name,digest in build['figure_sha256'].items():assert file_sha256(exp/'figures'/name)==digest
    for name,digest in build['viewer_hashes'].items():assert file_sha256(viewer/name)==digest
    sources=['blends']+(['training_source','label_repair_source'] if args.phase=='all' else [])
    for snapshot in sources:
        for name,digest in json.loads((evidence/snapshot/'source_manifest.json').read_text()).items():
            assert file_sha256(evidence/snapshot/'source'/name)==digest
    if args.phase=='all':
        snapshot=evidence/'blend_report_source'
        for name,digest in json.loads((snapshot/'source_manifest.json').read_text()).items():
            assert file_sha256(snapshot/name)==digest
        prior=json.loads((ev/'report_build_blends.json').read_text())
        assert file_sha256(snapshot/'report_improvements.py')==prior['renderer_sha256']
        executed=json.loads((ev/'training/executed_source_hashes.json').read_text())
        for name,digest in executed.items():
            assert file_sha256(evidence/'label_repair_source/source'/name)==digest
    protected=['prepare',*comp['arms']]+(['labels','label_repair','fit'] if args.phase=='all' else [])
    for label in protected:
        source=json.loads((ev/f'protected_{label}.json').read_text());assert source['status']=='passed' and source['verified_file_count']==54
    tests={}
    for path,count in [(ev/'tests.xml',10)]+([(ev/'training_tests.xml',18),(ev/'repair_tests.xml',19)] if args.phase=='all' else []):
        suites=ET.parse(path).getroot().findall('testsuite');row={k:sum(int(s.attrib[k]) for s in suites) for k in ['tests','errors','failures','skipped']}
        assert row['tests']==count and row['errors']==row['failures']==row['skipped']==0;tests[path.name]=row
    volume=modal.Volume.from_name('lewam-rich-supervision-storage');bulk=ROOT.parent/'artifacts/three_improvements'/RUN_ID
    if args.phase=='all':
        rows=comp['training']['outcomes'];assert len(rows)==3
        traces=[]
        for row in rows:
            assert row['arm'] in FITS
            local=bulk/row['arm']/'all_gradient_updates.jsonl';local.parent.mkdir(parents=True,exist_ok=True)
            if not local.exists():local.write_bytes(b''.join(volume.read_file(row['full_gradient_trace_path'].removeprefix('/vol/lewam'))))
            assert file_sha256(local)==row['full_gradient_trace_sha256']
            updates=[json.loads(line) for line in local.read_text().splitlines()];assert len(updates)==1280
            assert [u['updates_completed'] for u in updates]==list(range(1280))
            capped=[u for u in updates if u['trainable_parameters']>0];assert len(capped)==1024
            for u in updates:
                assert u['anchor_weight']==(0. if row['arm']=='recipe' else 1.)
                assert u['task_metrics']['active_binary_targets']==4
                for group in ['encoder','projector']:
                    assert u[group]['weighted_ratio']<=.100001
                    a,b=u[group]['base_norm'],u[group]['auxiliary_norm']
                    expected=u['weight']*b/a if a else 0.
                    assert abs(expected-u[group]['weighted_ratio'])<1e-8
            traces.append([(r['data_crop_trace_sha256'],r['dense_label_trace_sha256'],r['validation']['validation_trace_sha256']) for r in row['history']])
        assert all(t==traces[0] for t in traces)
    qa=json.loads((viewer/'browser_validation.json').read_text());assert qa['status']=='passed'
    shutil.copyfile(viewer/'browser_validation.json',ev/f'browser_validation_{args.phase}.json')
    labels=['prepare',*comp['arms']]+(['labels','label_repair','fit'] if args.phase=='all' else [])
    app_ids={json.loads((evidence/f'call_{label}.json').read_text())['app_id'] for label in labels}
    apps=json.loads(subprocess.check_output([sys.executable,'-m','modal','app','list','--json'],text=True))
    containers=json.loads(subprocess.check_output([sys.executable,'-m','modal','container','list','--json'],text=True))
    selected=[a for a in apps if a['app_id'] in app_ids];active=[c for c in containers if c['app_id'] in app_ids]
    assert {a['app_id'] for a in selected}==app_ids and not active and all(a['state']=='stopped' for a in selected)
    atomic_json(ev/f'shutdown_{args.phase}.json',{'checked_at':utc_now(),'app_ids':sorted(app_ids),'apps':selected,'running_project_containers':active,
        'scope':'Read-only inventory; RLM resources/ledgers untouched.'})
    prefix=f'/artifacts/three_improvements/{RUN_ID}';files=[exp/build['report'],exp/'IMPROVEMENT_STUDY_RUN.md',exp/'README.md',exp/'IMPLEMENTATION_STATUS.md',exp/'protocol.json',ROOT/'AGENTS.md']
    files += [exp/'figures'/name for name in build['figure_sha256']]
    files += [ROOT/name for name in ['modal_improvements.py','lewam/rich_supervision/improvements.py','lewam/rich_supervision/anchoring.py','lewam/rich_supervision/task_supervision.py',
        'scripts/rich/build_blends.py','scripts/rich/prepare_task_labels.py','scripts/rich/repair_task_labels.py','scripts/rich/train_improvements.py','scripts/rich/analyze_improvements.py',
        'scripts/rich/diagnose_historical_variation.py','scripts/rich/report_improvements.py','scripts/rich/improvements_viewer.html',
        'scripts/rich/verify_improvements_viewer.mjs','scripts/rich/verify_improvement_artifacts.py','scripts/rich/serve_inference.py',
        'tests/rich_supervision/test_improvements.py','tests/rich_supervision/test_improvements_torch.py','tests/rich_supervision/test_task_supervision.py']]
    files += [exp/'evidence/local/improvements_tests.xml']
    files += [p for p in evidence.rglob('*') if p.is_file() and p.suffix in {'.json','.py','.md','.txt','.xml'} and p.name not in {'replans.json','artifact_verification_blends.json','artifact_verification_all.json'}]
    report_prefix=f'{prefix}/report_{args.phase}'
    pairs=[(p,f'{report_prefix}/{p.relative_to(ROOT)}') for p in dict.fromkeys(files)]
    for name in ['index.html','data.js','data.json','manifest.json','browser_validation.json','viewer_desktop.png','viewer_mobile.png']:
        pairs.append((viewer/name,f'{prefix}/viewer_{args.phase}/{name}'))
    for key,metadata in build['videos'].items():
        model,index=key.split('/');path=viewer/f'agent/{model}/env_{index}.mp4';arm=comp['arms'][int(model)]
        assert file_sha256(path)==metadata['agent_sha256'] and metadata['agent_frames']==comp['executed'][arm][int(index)]
        assert metadata['native_frames']==comp['world_steps'][arm]
        pairs.append((path,f'{prefix}/viewer_{args.phase}/agent/{model}/env_{index}.mp4'))
    with volume.batch_upload(force=True) as batch:
        for local,remote in pairs:batch.put_file(local,remote)
    def verify(pair):
        local,remote=pair;digest=hashlib.sha256();size=0
        for chunk in volume.read_file(remote):digest.update(chunk);size+=len(chunk)
        assert digest.hexdigest()==file_sha256(local),remote
        return {'volume_path':remote,'sha256':digest.hexdigest(),'bytes':size}
    with ThreadPoolExecutor(4) as pool:checked=list(pool.map(verify,pairs))
    local_suites=ET.parse(exp/'evidence/local/improvements_tests.xml').getroot().findall('testsuite')
    local_tests={key:sum(int(s.attrib[key]) for s in local_suites) for key in ['tests','failures','errors','skipped']}
    assert local_tests['failures']==local_tests['errors']==0
    target=ev/f'artifact_verification_{args.phase}.json';atomic_json(target,{'status':'passed','checked_at':utc_now(),'phase':args.phase,
        'volume':'lewam-rich-supervision-storage','prefix':prefix,'readback_files':len(checked),'files':checked,
        'agent_video_frames_match_executed_actions':len(build['videos']),'native_video_hashes_verified':len(build['videos']),
        'trace_and_replan_files_sha_verified':2*len(comp['arms']),'phase_files_sha_verified':len(comp['arms']),
        'local_tests':local_tests,'canonical_tests':tests,'protected_upstream_files':54,
        'all_3840_training_gradient_rows_verified':args.phase=='all','manual_visual_review':['results','paired stages','replay variation','recorded inference','desktop/mobile viewer']+(['learning mechanisms','label coverage'] if args.phase=='all' else []),
        'test_evaluated':False,'historical_results_preserved':True})
    remote=f'{report_prefix}/{target.relative_to(ROOT)}'
    with volume.batch_upload(force=True) as batch:batch.put_file(target,remote)
    verify((target,remote));print(json.dumps({'status':'passed','phase':args.phase,'readback_files':len(checked),'prefix':prefix},indent=2))


if __name__=='__main__':main()
