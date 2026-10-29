"""Build an inspectable fixed local pilot contract; starts no fits or rollouts."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import file_sha256
from lewam.rich_supervision.history_pilot import ARMS,population,epoch_schedule
from scripts.rich.research_program import write_new


def main():
    import h5py,numpy as np
    base=ROOT.parent/'artifacts/research_v2'
    cache=base/'history_pilot_fit_cache_v1'
    validation=json.loads((base/'history_pilot_cache_validation_v1/results.json').read_text())
    if validation['status']!='passed_fit_cache_validation' or validation['manifest_sha256']!=file_sha256(cache/'manifest.json'):
        raise ValueError('Unvalidated cache')
    manifest=json.loads((cache/'manifest.json').read_text())
    old=json.loads((base/'information_cache_contract_v1.json').read_text())
    ordinary=population(manifest['inventory'],'ordinary');corrective=population(manifest['inventory'],'corrective')
    schedule=epoch_schedule(len(ordinary),len(corrective),4,7,0)
    dataset=ROOT.parent/'artifacts/square/source/demo_v15.hdf5'
    if file_sha256(dataset)!=old['dataset_sha256']:raise ValueError('Dataset mismatch')
    cases=[]
    with h5py.File(dataset,'r') as h5:
        for episode in sorted(old['split']['partitions']['development']):
            demo=h5['data'][episode]
            for seed in (20261101,20261102):
                cases.append(dict(episode_id=episode,flow_seed=seed,environment_seed=20261029,horizon=400,
                    state_sha256=hashlib.sha256(np.asarray(demo['states'][0],dtype=np.float64).tobytes()).hexdigest(),
                    xml_sha256=hashlib.sha256(demo.attrs['model_file'].encode()).hexdigest()))
    files=['scripts/rich/run_history_pilot.py','scripts/rich/evaluate_history_pilot.py',
        'lewam/rich_supervision/history_pilot.py','lewam/rich_supervision/history_pilot_runner.py',
        'lewam/rich_supervision/history_pilot_data.py','lewam/rich_supervision/history_pilot_cache.py',
        'lewam/rich_supervision/history_pilot_eval.py','lewam/rich_supervision/action_history_model.py',
        'lewam/rich_supervision/action_history_data.py','lewam/rich_supervision/action_history_policy.py',
        'lewam/rich_supervision/executed_action_history.py','lewam/rich_supervision/research_models.py',
        'lewam/models/lewam.py','lewam/models/encoders.py','lewam/train/datasets.py','lewam/eval/policy.py']
    result=dict(version='history-pilot-v1',status='ready_local_pilot',execution_started=False,
        paid_execution_authorized=False,arms=list(ARMS),seed=7,passes=10,batch_size_per_source=4,
        ordinary_starts=len(ordinary),corrective_starts=len(corrective),updates_per_arm=len(schedule)*10,
        examples_per_arm=dict(ordinary=len(ordinary)*10,corrective_rich_only=len(corrective)*10),
        objective='ordinary native loss plus unit-weight corrective native loss on scheduled corrective microbatches',
        native_weights=dict(action=1,world=1,regularization=.04),optimizer=dict(name='AdamW',lr=1e-5,
            weight_decay=1e-4,gradient_clip_norm=1,learning_rate_schedule='constant'),
        model_mode='train; native trainability; zero history adapter; no auxiliary loss',
        preprocessing='fixed 202x202 center crop and native image normalization; no random augmentation',
        history_corruption='none; explicitly exploratory clean-history pilot',checkpoint_every=100,
        endpoint='pass 10 only; no intermediate-score selection',
        limits=dict(seconds_per_invocation=7200,evaluation_seconds_per_arm=7200,minimum_free_bytes=50*1024**3),
        stopping='Stop on integrity/numeric failure; retain partial artifacts; no automatic retry, expansion or evaluation',
        cache=dict(path=str(cache.relative_to(ROOT.parent)),manifest_sha256=file_sha256(cache/'manifest.json')),
        dataset_sha256=old['dataset_sha256'],assets={name:old['assets'][name]['sha256'] for name in ('lewam_best.pt','lewam_config.json')},
        source_hashes={p:file_sha256(ROOT/p) for p in files},
        evaluation=dict(cases=cases,execution_prefix=2,action_clipping=[-1,1],scored_cases_per_arm=len(cases),
            total_cases_including_frozen=len(cases)*5,selection='development only; all outcomes retained',
            interpretation='24 reused diagnostic development episodes, source pretraining exposure; not fresh confirmation',
            advance_gate='At least +5 percentage points rich-minus-ordinary within architecture; retain all arms; independent seeds and fresh confirmation still required'))
    write_new(ROOT/'experiments/rich_supervision/research_v2/HISTORY_PILOT_CONTRACT.json',result)


if __name__=='__main__':main()
