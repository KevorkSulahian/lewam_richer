"""Fixed paired interventions at unfinished policy-visited TRAIN states."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import os
import sys
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.rss_study import output_root, paired_source_gate
from lewam.rich_supervision.square_corrections import source_root, SOURCE_SHA, CONFIG_SHA, scene, controller_digest
from lewam.rich_supervision.square import DATASET_SHA256, prepared_root, array_hash
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from scripts.rich.qualify_square_corrections import reference
from scripts.rich.qualify_rss_corrections import snapshot, telemetry, record_continuation

CASES=((80,7007001),(120,7007002))


def main():
    import torch,h5py
    from lewam.models.lewam import build_model
    from lewam.rich_supervision.square_training import configure
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.rich_supervision.square_policy import make_policy, policy_pixels
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True)
    p.add_argument('--resume-contract',type=Path)
    a=p.parse_args();root=output_root(a.storage)
    qualification=root/'qualification/qualification-v1'
    assert json.loads((qualification/'gate.json').read_text())['passed']
    qualified=json.loads((qualification/'invocation.json').read_text())
    assert qualified['reset_controller_digest']==controller_digest()
    assert qualified['progress_controller_sha256']==file_sha256(ROOT/'lewam/rich_supervision/rss_corrections.py')
    source=a.storage/'datasets/square/ph/demo_v15.hdf5';assert file_sha256(source)==DATASET_SHA256
    split=json.loads((prepared_root(a.storage)/'split.json').read_text())
    episodes=sorted(split['partitions']['train']);assert len(episodes)==120
    inventory={r['episode_id']:r for r in split['episodes']}
    out=root/'collection-v1';out.mkdir(parents=True,exist_ok=True)
    records=[];noise=[];completed=set()
    if a.resume_contract:
        from lewam.rich_supervision.rss_reference import reference as recovered_reference
        contract=json.loads(a.resume_contract.read_text())
        assert contract['status']=='passed' and contract['completed_cases']==214 and contract['remaining_cases']==26
        assert file_sha256(out/'records.json')==contract['prior_records_sha256']
        records=json.loads((out/'records.json').read_text());assert len(records)==214
        noise=json.loads((out/'noise_trace.json').read_text())
        completed={r['takeover_id'] for r in records};assert len(completed)==214
        for r in records:
            for item in r['pair']:assert file_sha256(item['path'])==item['trace_sha256']
        reference_for_run=recovered_reference
    else:
        assert not (out/'invocation.json').exists(),'Preserve completed/ambiguous attempts; never repeat collection'
        reference_for_run=reference
    weights=source_root(a.storage)/'lewam_best.pt';config_path=source_root(a.storage)/'lewam_config.json'
    assert file_sha256(weights)==SOURCE_SHA and file_sha256(config_path)==CONFIG_SHA
    config=json.loads(config_path.read_text());configure();model=build_model(config).cuda().eval()
    model.load_state_dict(torch.load(weights,map_location='cuda',weights_only=True),strict=True)
    dummy=SimpleNamespace(num_envs=1,action_space=SimpleNamespace(shape=(1,7)))
    invocation_path=out/('recovery_invocation.json' if a.resume_contract else 'invocation.json')
    assert not invocation_path.exists(),'Do not repeat an owned recovery'
    atomic_json(invocation_path,dict(created_at=utc_now(),episodes=episodes,cases=CASES,
        attempts=240,scope='unfinished states at fixed interventions, not diagnosed failures',
        source_weights_sha256=SOURCE_SHA,source_config_sha256=CONFIG_SHA,dataset_sha256=DATASET_SHA256,
        reset_controller_digest=controller_digest(),progress_controller_sha256=qualified['progress_controller_sha256'],
        qualification_gate_sha256=file_sha256(qualification/'gate.json'),
        scripts={str(p.relative_to(ROOT)):file_sha256(p) for p in (Path(__file__),ROOT/'scripts/rich/qualify_rss_corrections.py')},test_access=False))
    with h5py.File(source,'r') as h:
        runtime=SquareRuntime(json.loads(h['data'].attrs['env_args']))
        try:
            for ordinal,episode in enumerate(episodes):
                if all(f'{episode}_t{takeover}_s{seed}' in completed for takeover,seed in CASES):continue
                group=h['data'][episode]
                try:
                    ref,xml,initial=reference_for_run(runtime,group)
                except AssertionError as exc:
                    # An unusable expert reference is a source failure, not license
                    # to substitute a more convenient demonstration.
                    for takeover,seed in CASES:
                        if f'{episode}_t{takeover}_s{seed}' in completed:continue
                        records.append(dict(takeover_id=f'{episode}_t{takeover}_s{seed}',episode_id=episode,
                            partition='train',takeover_step=takeover,flow_seed=seed,prefix_steps=0,
                            already_completed=False,source_unavailable=True,source_error=str(exc),pair=[],
                            reset_success=False,progress_success=False,restoration_verified=False))
                    atomic_json(out/'records.json',records)
                    print(json.dumps(dict(episode_id=episode,source_unavailable=True,error=str(exc))),flush=True)
                    continue
                np.savez_compressed(out/f'{episode}_reference.npz',**ref)
                close=int(ref['close_index']);settled=float(np.median(ref['nut'][10:min(30,close),2,3]))
                assert np.isfinite(settled)
                for takeover,seed in CASES:
                    key=f'{episode}_t{takeover}_s{seed}'
                    if key in completed:continue
                    assert not (out/(key+'_started.json')).exists(),'Ambiguous unrecorded attempt; audit instead of repeating'
                    atomic_json(out/(key+'_started.json'),dict(created_at=utc_now(),episode_id=episode,takeover_step=takeover,flow_seed=seed))
                    image=runtime.reset(xml,initial)
                    assert array_hash(image)==inventory[episode]['initial_rgb_sha256']
                    policy=make_policy(model,config,seed,noise);policy.set_env(dummy);policy.episode_id=episode;policy.replans=0
                    prefix=[];prefix_images=[image];prefix_states=[];prefix_post=[];prefix_meta=[];ever_success=False
                    for _ in range(takeover):
                        raw=np.asarray(policy.get_action(dict(pixels=policy_pixels(image),terminated=np.zeros(1,bool))))[0]
                        assert raw.shape==(7,) and np.isfinite(raw).all()
                        action=np.clip(raw,-1,1).astype(np.float32)
                        prefix_states.append(runtime.state());prefix.append(action)
                        image,success=runtime.step(action);prefix_post.append(runtime.state());prefix_images.append(image)
                        prefix_meta.append(telemetry(runtime.env.env,settled,'frozen_policy'))
                        ever_success|=success
                        if success:break
                    prefix=np.asarray(prefix)
                    np.savez_compressed(out/(key+'_prefix.npz'),actions=prefix,pixels=np.asarray(prefix_images),
                        states=np.asarray(prefix_states),post_states=np.asarray(prefix_post))
                    atomic_json(out/(key+'_prefix.json'),prefix_meta)
                    row=dict(takeover_id=key,episode_id=episode,partition='train',takeover_step=takeover,flow_seed=seed,
                        prefix_steps=len(prefix),already_completed=ever_success,pair=[],reset_success=False,progress_success=False,
                        restoration_verified=False,prefix_sha256=file_sha256(out/(key+'_prefix.npz')))
                    if not ever_success:
                        expected=snapshot(runtime)
                        for arm in ('reset','progress'):
                            r=record_continuation(runtime,ref,xml,initial,prefix,expected,settled,arm,out/(key+'_'+arm))
                            row['pair'].append(r);row[arm+'_success']=r['qualified_success']
                        row['restoration_verified']=all(r['state_restoration_max_error']<=1e-10 and r['rgb_restoration_max_error']==0 for r in row['pair'])
                    records.append(row);atomic_json(out/'records.json',records);atomic_json(out/'noise_trace.json',noise)
                    atomic_json(out/'progress.json',dict(completed_attempts=len(records),total_attempts=240,
                        completed_episodes=ordinal,paired_successes=sum(r['reset_success'] and r['progress_success'] for r in records),updated_at=utc_now()))
                    print(json.dumps({k:row[k] for k in ('takeover_id','already_completed','reset_success','progress_success')}),flush=True)
        finally:runtime.close()
    assert len(records)==240
    gate=paired_source_gate(records);atomic_json(out/'gate.json',gate)
    atomic_json(out/'summary.json',dict(status='complete',gate=gate,attempts=240,
        unfinished=sum(not r['already_completed'] for r in records),already_completed=sum(r['already_completed'] for r in records),
        reset_completions=sum(r['reset_success'] for r in records),progress_completions=sum(r['progress_success'] for r in records),
        records_sha256=file_sha256(out/'records.json'),noise_sha256=file_sha256(out/'noise_trace.json'),
        human_review='pending',training_submitted=False,test_access=False))
    print(json.dumps(gate),flush=True)


if __name__=='__main__':main()
