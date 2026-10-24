"""Freeze fresh native-distribution initializations without policy inference."""
from pathlib import Path
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.rss_study import output_root
from lewam.rich_supervision.rss_fitting import DEVELOPMENT_NOISE,CONFIRMATION_NOISE,EVALUATION_DIR
from lewam.rich_supervision.square import prepared_root,DATASET_SHA256,array_hash
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    import h5py
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from scripts.rich.diagnose_replay import controller_values,HIDDEN
    from lewam.rich_supervision.replay import array_sha256
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True)
    a=p.parse_args();root=output_root(a.storage);out=root/EVALUATION_DIR;out.mkdir(parents=True,exist_ok=True)
    assert not (out/'invocation.json').exists(),'Do not regenerate a frozen evaluation set'
    atomic_json(out/'invocation.json',dict(created_at=utc_now(),development=30,confirmation=50,
        seed_base=2026102401,maximum_candidates=160,policy_inference_calls=0,test_data_read=False))
    split=json.loads((prepared_root(a.storage)/'split.json').read_text())
    seen_states={r['initial_state_sha256'] for r in split['episodes']};seen_rgb={r['initial_rgb_sha256'] for r in split['episodes']}
    source=a.storage/'datasets/square/ph/demo_v15.hdf5';assert file_sha256(source)==DATASET_SHA256
    with h5py.File(source,'r') as h:metadata=json.loads(h['data'].attrs['env_args'])
    records=[];rejected=[];canonicalization=[];tick=time.monotonic()
    for candidate in range(160):
        seed=2026102401+candidate;runtime=SquareRuntime(metadata,seed=seed)
        try:
            task=runtime.env.env;state=runtime.state();image=runtime.image();native=runtime.env.get_state()
            xml=native.get('model') or task.sim.model.get_xml()
            if isinstance(xml,bytes):xml=xml.decode()
            assert state.shape==(45,) and np.isfinite(state).all() and not runtime.success()
            target=runtime.geometry();assert np.isfinite(target).all()
            raw_state=state.copy();raw_image=image.copy()
            image=runtime.reset(xml,state,seed=seed);state=runtime.state()
            drift=float(np.max(np.abs(state-raw_state)))
            raw_error=float(np.abs(image.astype(float)-raw_image.astype(float)).mean())
            restored=runtime.reset(xml,state,seed=seed)
            repeat_state_error=float(np.max(np.abs(runtime.state()-state)))
            repeat_rgb_error=int(np.abs(restored.astype(int)-image.astype(int)).max())
            canonicalization.append(dict(candidate=candidate,raw_state_sha256=array_hash(raw_state),
                raw_rgb_sha256=array_hash(raw_image),raw_to_canonical_state_max_error=drift,
                raw_to_canonical_rgb_mae=raw_error,repeat_state_max_error=repeat_state_error,repeat_rgb_max_error=repeat_rgb_error))
            atomic_json(out/'canonicalization.json',canonicalization)
            assert drift<=1e-12,'XML/state canonicalization changed the physical initialization'
            assert np.array_equal(runtime.state(),state) and np.array_equal(restored,image),'Canonical fresh reset is not repeatable'
            state_sha=array_hash(state);rgb_sha=array_hash(image)
            if state_sha in seen_states or rgb_sha in seen_rgb:
                rejected.append(dict(candidate=candidate,seed=seed,reason='Exact old/new initial state or image duplicate'));continue
            seen_states.add(state_sha);seen_rgb.add(rgb_sha)
            partition='development' if len(records)<30 else 'confirmation'
            key=f'{partition}_{len(records) if partition=="development" else len(records)-30:03d}'
            directory=out/partition;directory.mkdir(exist_ok=True)
            np.save(directory/(key+'.npy'),state);(directory/(key+'.xml')).write_text(xml)
            record=dict(episode_id=key,partition=partition,constructor_seed=seed,reset_seed=seed,
                initial_state_sha256=state_sha,initial_rgb_sha256=rgb_sha,
                state_file=f'{partition}/{key}.npy',xml_file=f'{partition}/{key}.xml',
                xml_sha256=file_sha256(directory/(key+'.xml')),
                controller={k:array_sha256(v) for k,v in controller_values(runtime).items()},
                hidden={k:array_sha256(np.asarray(getattr(task.sim.data,k))) for k in HIDDEN if hasattr(task.sim.data,k)})
            records.append(record);atomic_json(out/'progress.json',dict(prepared_initializations=len(records),candidate=candidate,updated_at=utc_now()))
        finally:runtime.close()
        if len(records)==80:break
    assert len(records)==80
    manifests={}
    for partition,seeds in [('development',DEVELOPMENT_NOISE),('confirmation',CONFIRMATION_NOISE)]:
        manifest=dict(status='passed',partition=partition,records=[r for r in records if r['partition']==partition],
            noise_seeds=seeds,native_action_budget=400,execute_actions=5,history_frames=2,history_stride=1,flow_steps=8,
            outcomes_used_for_selection=False,policy_inference_calls=0,source_dataset_sha256=DATASET_SHA256)
        path=out/(partition+'.json');atomic_json(path,manifest);manifests[partition]=file_sha256(path)
    atomic_json(out/'rejected_candidates.json',rejected)
    atomic_json(out/'manifest.json',dict(status='passed',created_at=utc_now(),partitions=manifests,development_cases=30,confirmation_cases=50,
        total_initializations=80,raw_dataset_read='environment metadata only; prior initialization hashes used for duplicate rejection',
        distribution='Pinned native factory draws, canonicalized by XML/state export/import; physically unchanged within1e-12; not exact curated dataset distribution',
        policy_inference_calls=0,seconds=time.monotonic()-tick,source_script_sha256=file_sha256(__file__)))
    print(json.dumps(dict(status='passed',initializations=80,rejected_candidates=len(rejected))),flush=True)


if __name__=='__main__':main()
