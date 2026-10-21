"""Independent local readback of native outcomes and matched inference evidence."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.recovery_location import RUN_ID,REFERENCE_RUN,FLOW_SEEDS,ARMS
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.coverage import episode_seed
from lewam.rich_supervision.replay import validate_execution_masks
from lewam.rich_supervision.baseline import episode_successes
from scripts.rich.analyze_coverage import paired
from scripts.rich.report_improvements import frame_count


def main():
    import modal
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID;fit=ev/'recovery_location'
    old=ROOT/'experiments/rich_supervision/evidence/modal'/REFERENCE_RUN/'self_recovery_fit'
    bulk=ROOT.parent/'artifacts/recovery_location'/RUN_ID
    remote=f'/results/rich_supervision/modal/{RUN_ID}/recovery_location';volume=modal.Volume.from_name('lewam-rich-supervision-storage')
    runtime=json.loads((fit/'runtime_verification.json').read_text());assert runtime['status']=='passed' and runtime['every_action_target_exact'] and runtime['every_temporal_window_exact']
    source=json.loads((ev/'pilot_source/source_manifest.json').read_text())
    for name,digest in source['files'].items():assert file_sha256(ev/'pilot_source/source'/name)==digest
    registry=json.loads((fit/'checkpoints.json').read_text());assert set(registry['candidates'])==set(ARMS)
    def retrieve(remote_path,target,digest):
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():target.write_bytes(b''.join(volume.read_file(remote_path)))
        assert file_sha256(target)==digest
        return target
    for arm,entry in registry['candidates'].items():
        assert entry['updates']==9160 and entry['passes']==10 and entry['coverage']['minimum_exposure']==entry['coverage']['maximum_exposure']==10
        assert entry['sha256']==runtime['outcomes'][arm]['checkpoint_sha256']
        assert entry['source_sha256']==source['files']['scripts/rich/train_recovery_location.py']
        assert [r['pass_number'] for r in json.loads((fit/arm/'history.json').read_text())]==list(range(11))
        retrieve(f"/checkpoints/{entry['policy']}/lewam_best.pt",bulk/'checkpoints'/f'{arm}.pt',entry['sha256'])
    suites=ET.parse(fit/'tests.xml').getroot().findall('testsuite');tests={key:sum(int(s.attrib[key]) for s in suites) for key in ('tests','failures','errors','skipped')}
    assert tests['tests']>=9 and tests['failures']==tests['errors']==tests['skipped']==0
    outcomes={};draws={};videos={};traces={}
    for arm in ('frozen',*ARMS):
        for seed in FLOW_SEEDS:
            label=f'{arm}_{seed}';folder=(old if arm=='frozen' else fit)/'evaluations'/label
            outcome=json.loads((folder/'outcome.json').read_text());assert outcome['status']=='passed' and outcome['episodes']==30 and not outcome['test_evaluated']
            expected='f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0' if arm=='frozen' else registry['candidates'][arm]['sha256']
            assert outcome['checkpoint_sha256']==expected
            if arm!='frozen':assert outcome['source_sha256']['sidecar']==source['files']['scripts/rich/evaluate_recovery_location.py']
            result=list((folder/'native_output').rglob('*_results.txt'));assert len(result)==1
            assert episode_successes(result[0].read_text(),expected_count=30)==outcome['episode_successes']
            location=f'/results/rich_supervision/modal/{REFERENCE_RUN}/self_recovery_fit' if arm=='frozen' else remote
            trace_path=retrieve(f'{location}/evaluations/{label}/traces.npz',bulk/label/'traces.npz',outcome['trace_sha256'])
            allow=json.loads((folder/'allowlist.json').read_text())
            with np.load(trace_path) as trace:
                mask=trace['execution_masks'];validate_execution_masks(mask,trace['terminated'],trace['truncated'],[r['budget'] for r in allow])
                assert np.array_equal(trace['terminated'].any(0),outcome['episode_successes']) and np.isfinite(trace['actions'][mask]).all()
                traces[label]=dict(executed_steps=mask.sum(0).tolist(),trace_sha256=outcome['trace_sha256'])
            noise=retrieve(f'{location}/evaluations/{label}/noise_trace.json',bulk/label/'noise_trace.json',outcome['noise_trace_sha256'])
            counters=[0]*30;noise_draws={}
            for row in json.loads(noise.read_text()):
                for index,value,digest in zip(row['environments'],row['seeds'],row['noise_sha256']):
                    count=counters[index];assert value==episode_seed(outcome['episode_ids'][index],seed,count)
                    noise_draws[(index,count)]=(value,digest);counters[index]+=1
            draws[label]=noise_draws;outcomes[label]=outcome
            assert len(outcome['videos'])==30
            for name,row in outcome['videos'].items():videos[f'{label}/{name}']=dict(remote=f"{outcome['video_dir'].removeprefix('/vol/lewam')}/{name}",local=str(bulk/label/name),sha256=row['sha256'])
    def video(pair):
        key,row=pair;assert frame_count(retrieve(row['remote'],Path(row['local']),row['sha256']))>1;return key,row
    with ThreadPoolExecutor(4) as pool:videos=dict(pool.map(video,videos.items()))
    pairs={};matched={}
    for seed in FLOW_SEEDS:
        baseline=outcomes[f'frozen_{seed}']
        for arm in ARMS:
            label=f'{arm}_{seed}';candidate=outcomes[label]
            for key in ('initial','allowlist_sha256','episode_ids','constructor_seeds','process_seed','split_sha256'):assert candidate[key]==baseline[key]
            for key in ('policy','native_evaluator','task_definition'):assert candidate['source_sha256'][key]==baseline['source_sha256'][key]
            common=set(draws[label])&set(draws[f'frozen_{seed}']);assert len(common)>=30
            assert all(draws[label][k]==draws[f'frozen_{seed}'][k] for k in common)
            pairs[label]=paired(baseline['episode_successes'],candidate['episode_successes']);matched[label]=dict(common_draws=len(common),noise_bytes_exact=True)
        pairs[f'combined_vs_recovery_{seed}']=paired(outcomes[f'recovery_{seed}']['episode_successes'],outcomes[f'combined_{seed}']['episode_successes'])
    costs=[json.loads(p.read_text())['resource_proxy_usd_not_invoice'] for p in fit.glob('compute_*.json')]
    atomic_json(fit/'comparison.json',dict(status='passed',outcomes=outcomes,pairs=pairs,matched_noise=matched,videos=videos,traces=traces,canonical_tests=tests,
        checkpoint_and_data_cpu_verification=True,resource_proxy_usd_not_invoice=sum(costs)+runtime['resource_proxy_usd_not_invoice']+json.loads((fit/'prepared/preparation_continuation.json').read_text())['parent_resource_proxy_usd_not_invoice'],
        parent_preparation_resource_proxy_usd_not_invoice=json.loads((fit/'prepared/preparation_continuation.json').read_text())['parent_resource_proxy_usd_not_invoice'],new_native_rollouts=120,reused_frozen_rollouts=60,recorded_native_rollouts=180,unique_validation_starts=30,test_evaluated=False,
        analyzer_sha256=file_sha256(Path(__file__))))
    print(json.dumps(dict(status='passed',scores={k:r['successes'] for k,r in outcomes.items()})),flush=True)


if __name__=='__main__':main()
