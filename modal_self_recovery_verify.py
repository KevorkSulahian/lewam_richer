"""Independent CPU-only examination of persisted fitted weights and latent data."""
from pathlib import Path
import json
import os
import time
import modal
os.environ['LEWAM_RUNTIME_MINIMAL']='1'
from modal_lewam import image as base_image,volume,STORAGE,REMOTE
from lewam.rich_supervision.self_recovery import RUN_ID
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.remote_runtime import evidence_bundle,extract_evidence
ROOT=Path(__file__).resolve().parent
if not (ROOT/'pyproject.toml').exists():ROOT=REMOTE
image=base_image.add_local_file(ROOT/'modal_lewam.py','/root/modal_lewam.py')
app=modal.App('lewam-self-recovery-verify')


@app.function(image=image,cpu=(4,4),memory=(8192,8192),volumes={str(STORAGE):volume},
    timeout=300,retries=0,max_containers=1,single_use_containers=True,scaledown_window=2)
def verify():
    import h5py
    import hdf5plugin
    import numpy as np
    import torch
    from lewam.rich_supervision.reproducibility import state_hash
    from lewam.rich_supervision.finetuning import SOURCE_POLICY,SOURCE_SHA256
    from lewam.rich_supervision.recovery_fitting import qualifying_records
    tick=time.monotonic();torch.set_num_threads(4);torch.set_num_interop_threads(1)
    root=STORAGE/'results/rich_supervision/modal'/RUN_ID/'self_recovery_fit'
    with (root/'started_cpu_verification.json').open('x') as handle:json.dump({'single_use':True},handle)
    volume.commit()
    registry=json.loads((root/'training/checkpoints.json').read_text())
    source=STORAGE/'checkpoints'/SOURCE_POLICY
    assert file_sha256(source/'lewam_best.pt')==SOURCE_SHA256
    initial=torch.load(source/'lewam_best.pt',map_location='cpu',weights_only=True)
    config=json.loads((source/'lewam_config.json').read_text())
    source_encoder=state_hash({k:v for k,v in initial.items() if k.startswith('encoder.')})
    outcomes={}
    for arm in ('ordinary','recovery'):
        entry=registry['candidates'][arm];checkpoint=STORAGE/'checkpoints'/entry['policy']
        assert file_sha256(checkpoint/'lewam_best.pt')==entry['sha256']
        assert (checkpoint/'lewam_config.json').read_bytes()==(source/'lewam_config.json').read_bytes()
        final=torch.load(checkpoint/'lewam_best.pt',map_location='cpu',weights_only=True)
        assert set(initial)==set(final) and entry['initial_state_sha256']==state_hash(initial)
        changed=[name for name in initial if not torch.equal(initial[name],final[name])]
        assert changed and all(not name.startswith('encoder.') for name in changed)
        assert state_hash({k:v for k,v in final.items() if k.startswith('encoder.')})==source_encoder
        assert any('action' in name for name in changed)
        gradients=json.loads((root/'training'/arm/'gradients.json').read_text())
        assert len(gradients)==1280 and [r['step'] for r in gradients]==list(range(1280))
        assert all(np.isfinite([r['base'],r['anchor'],r['gradient_norm']]).all() and r['gradient_norm']>0 for r in gradients)
        outcomes[arm]=dict(checkpoint_sha256=entry['sha256'],config_bytes_exact=True,encoder_tensor_hash=source_encoder,
            encoder_exact=True,changed_tensor_count=len(changed),changed_names=changed,gradient_records=1280)
    a,b=registry['candidates'].values()
    assert a['common_ordinary_trace_sha256']==b['common_ordinary_trace_sha256']
    assert a['full_trace_sha256']!=b['full_trace_sha256']
    assert a['initial_validation']==b['initial_validation']
    cache=json.loads((root/'training/cache.json').read_text())
    assert file_sha256(root/'training/features.pt')==cache['sha256']
    pools=torch.load(root/'training/features.pt',map_location='cpu',weights_only=False)
    split=json.loads((STORAGE/'q/q-prepare-20261019-v4/split.json').read_text())
    inventory={r['episode_id']:r for r in split['episodes']}
    mean=torch.tensor(config['action_mean']);std=torch.tensor(config['action_std'])
    with h5py.File(STORAGE/'datasets/toolhang.h5','r') as h:
        for partition in ('train','validation'):
            assert [r['identity'] for r in pools[partition]]==split['partitions'][partition]
            for episode in pools[partition]:
                row=inventory[episode['identity']];offset,length=row['offset'],row['length']
                raw=torch.from_numpy(np.asarray(h['action'][offset:offset+length-1])).float()
                assert torch.equal(episode['actions'],(raw-mean)/std)
                assert episode['features'].shape==(length,config['z_dim']) and torch.isfinite(episode['features']).all()
    feasibility=STORAGE/'results/rich_supervision/modal'/RUN_ID/'self_recovery_v2/feasibility'
    summary=json.loads((feasibility/'summary.json').read_text());selected=qualifying_records(summary['records'])
    assert [r['identity'] for r in pools['recovery']]==[r['label'] for r in selected]
    for episode,row in zip(pools['recovery'],selected):
        path=feasibility/f"{row['label']}.npz";assert file_sha256(path)==row['trace_sha256']
        with np.load(path) as trace:
            raw=torch.from_numpy(trace['actions'][4:]).float()
            assert torch.equal(episode['actions'],(raw-mean)/std)
            assert len(episode['features'])==len(raw)+1 and torch.isfinite(episode['features']).all()
            assert row['episode_id'] in split['partitions']['train']
    seconds=time.monotonic()-tick
    receipt=dict(status='passed',outcomes=outcomes,cache_counts={k:len(v) for k,v in pools.items()},
        action_rows={k:sum(len(e['actions']) for e in v) for k,v in pools.items()},
        every_cached_action_target_exact=True,normalization_refitted=False,intervention_actions_removed=True,
        shared_ordinary_trace_exact=True,initial_validation_exact=True,test_evaluated=False,
        seconds=seconds,resource_proxy_usd_not_invoice=seconds*(4*.0000131+8*.00000222),
        source_sha256=file_sha256(Path(__file__)))
    atomic_json(root/'runtime_verification.json',receipt);volume.commit()
    return dict(summary=receipt,bundle=evidence_bundle(root))


@app.local_entrypoint()
def main():
    ev=ROOT/'experiments/rich_supervision/evidence/modal'/RUN_ID
    target=ev/'cpu_verification_source.py';target.write_bytes(Path(__file__).read_bytes())
    call=verify.spawn();atomic_json(ev/'call_cpu_verification.json',dict(app_id=app.app_id,call_id=call.object_id))
    result=call.get(timeout=330);extract_evidence(result['bundle'],ev/'self_recovery_fit')
    print(json.dumps({'status':result['summary']['status'],'counts':result['summary']['cache_counts']}),flush=True)
