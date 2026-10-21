"""Verify fixed fitting/evaluation artifacts and paired outcomes without GPU access."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.self_recovery import RUN_ID,FLOW_SEEDS
from lewam.rich_supervision.coverage import episode_seed
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.replay import validate_execution_masks
from lewam.rich_supervision.baseline import episode_successes
from scripts.rich.analyze_coverage import paired
from scripts.rich.report_improvements import frame_count


def main():
    import modal
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    fit=ev/'self_recovery_fit';bulk=ROOT.parent/'artifacts/self_recovery_fit'/RUN_ID
    remote=f'/results/rich_supervision/modal/{RUN_ID}/self_recovery_fit'
    volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    def retrieve(path,target,digest=None):
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():target.write_bytes(b''.join(volume.read_file(path)))
        if digest:assert file_sha256(target)==digest
        return target
    runtime=json.loads((fit/'runtime_verification.json').read_text());assert runtime['status']=='passed'
    assert runtime['cache_counts']=={'train':120,'validation':30,'recovery':7}
    assert runtime['action_rows']['recovery']==1894
    assert runtime['every_cached_action_target_exact'] and runtime['intervention_actions_removed']
    assert runtime['source_sha256']==file_sha256(ev/'cpu_verification_source.py')
    registry=json.loads((fit/'training/checkpoints.json').read_text());assert set(registry['candidates'])=={'ordinary','recovery'}
    manifest=ROOT/'experiments/rich_supervision/SELF_RECOVERY_FIT.json'
    training=json.loads((fit/'training/summary.json').read_text())
    assert training['status']=='passed' and training['fit_manifest_sha256']==file_sha256(manifest)
    for name,digest in json.loads((ev/'fit_source/source_manifest.json').read_text()).items():
        assert file_sha256(ev/'fit_source/source'/name)==digest
    assert training['source_sha256']==file_sha256(ev/'fit_source/source/scripts/rich/train_self_recovery.py')
    suites=ET.parse(fit/'tests.xml').getroot().findall('testsuite')
    tests={k:sum(int(s.attrib[k]) for s in suites) for k in ['tests','failures','errors','skipped']}
    assert tests['tests']==8 and tests['failures']==tests['errors']==tests['skipped']==0
    for arm,entry in registry['candidates'].items():
        assert entry['updates']==1280 and entry['encoder_exact']
        assert entry['sha256']==runtime['outcomes'][arm]['checkpoint_sha256']
        history=json.loads((fit/'training'/arm/'history.json').read_text())
        assert [r['updates'] for r in history]==[256,512,768,1024,1280]
        gradients=json.loads((fit/'training'/arm/'gradients.json').read_text())
        assert len(gradients)==1280 and np.isfinite([[r['base'],r['anchor'],r['gradient_norm']] for r in gradients]).all()
        # Hash every persisted checkpoint byte; tensors were independently checked by CPU.
        path=retrieve(f"/checkpoints/{entry['policy']}/lewam_best.pt",bulk/'checkpoints'/f'{arm}.pt',entry['sha256'])
        assert path.stat().st_size>1000
    outcomes={};draws={};videos={};traces={}
    for arm in ('frozen','ordinary','recovery'):
        for seed in FLOW_SEEDS:
            label=f'{arm}_{seed}';folder=fit/'evaluations'/label
            outcome=json.loads((folder/'outcome.json').read_text())
            assert outcome['status']=='passed' and outcome['episodes']==30 and not outcome['test_evaluated']
            expected='f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0' if arm=='frozen' else registry['candidates'][arm]['sha256']
            assert outcome['checkpoint_sha256']==expected
            paths=list((folder/'native_output').rglob('*_results.txt'));assert len(paths)==1
            assert episode_successes(paths[0].read_text(),expected_count=30)==outcome['episode_successes']
            path=retrieve(f'{remote}/evaluations/{label}/traces.npz',bulk/label/'traces.npz',outcome['trace_sha256'])
            allow=json.loads((folder/'allowlist.json').read_text())
            with np.load(path) as trace:
                mask=trace['execution_masks'];assert mask.shape[1]==30
                validate_execution_masks(mask,trace['terminated'],trace['truncated'],[r['budget'] for r in allow])
                assert np.array_equal(trace['terminated'].any(0),outcome['episode_successes'])
                assert np.isfinite(trace['actions'][mask]).all()
                traces[label]=dict(executed_steps=mask.sum(0).tolist(),trace_sha256=outcome['trace_sha256'])
            noise=retrieve(f'{remote}/evaluations/{label}/noise_trace.json',folder/'noise_trace.json',outcome['noise_trace_sha256'])
            counters=[0]*30;noise_draws={}
            for row in json.loads(noise.read_text()):
                for index,value,digest in zip(row['environments'],row['seeds'],row['noise_sha256']):
                    count=counters[index];assert value==episode_seed(outcome['episode_ids'][index],seed,count)
                    noise_draws[(index,count)]=(value,digest);counters[index]+=1
            draws[label]=noise_draws;outcomes[label]=outcome
            for name,record in outcome['videos'].items():
                assert len(outcome['videos'])==30
                videos[f'{label}/{name}']=dict(remote=f"{outcome['video_dir'].removeprefix('/vol/lewam')}/{name}",
                    local=str(bulk/label/name),sha256=record['sha256'])
    def verify_video(pair):
        key,row=pair;path=retrieve(row['remote'],Path(row['local']),row['sha256']);assert frame_count(path)>1
        return key,row
    with ThreadPoolExecutor(4) as pool:videos=dict(pool.map(verify_video,videos.items()))
    pairs={};noise_checks={};repeat={}
    for seed in FLOW_SEEDS:
        base=outcomes[f'frozen_{seed}']
        old=ROOT/'experiments/rich_supervision/evidence/modal/coverage-duration-20261020-v1/coverage_duration/evaluations'/f'frozen_{seed}_r0/outcome.json'
        previous=json.loads(old.read_text())
        repeat[str(seed)]=dict(outcomes_equal=base['episode_successes']==previous['episode_successes'],
            numeric_trace_archive_equal=base['trace_sha256']==previous['trace_sha256'])
        for arm in ('ordinary','recovery'):
            label=f'{arm}_{seed}';candidate=outcomes[label]
            assert candidate['initial']==base['initial'] and candidate['allowlist_sha256']==base['allowlist_sha256']
            assert candidate['source_sha256']==base['source_sha256']
            common=set(draws[label])&set(draws[f'frozen_{seed}']);assert len(common)>=30
            assert all(draws[label][k]==draws[f'frozen_{seed}'][k] for k in common)
            pairs[label]=paired(base['episode_successes'],candidate['episode_successes'])
            noise_checks[label]=dict(common_draws=len(common),noise_bytes_exact=True)
        pairs[f'recovery_vs_ordinary_{seed}']=paired(outcomes[f'ordinary_{seed}']['episode_successes'],outcomes[f'recovery_{seed}']['episode_successes'])
    costs=[json.loads(p.read_text()) for p in fit.glob('compute_*.json')]
    for stage in ('self_recovery','self_recovery_v2'):costs.append(json.loads((ev/stage/'compute.json').read_text()))
    total=sum(r['resource_proxy_usd_not_invoice'] for r in costs)+runtime['resource_proxy_usd_not_invoice']
    atomic_json(fit/'comparison.json',dict(status='passed',outcomes=outcomes,pairs=pairs,matched_noise=noise_checks,
        previous_frozen_repeat=repeat,videos=videos,traces=traces,canonical_tests=tests,
        checkpoint_and_data_cpu_verification=True,resource_proxy_usd_not_invoice=total,
        recorded_native_rollouts=180,unique_validation_starts=30,test_evaluated=False,
        analyzer_sha256=file_sha256(Path(__file__))))
    print(json.dumps(dict(status='passed',scores={k:v['successes'] for k,v in outcomes.items()},pairs=pairs)))


if __name__=='__main__':main()
