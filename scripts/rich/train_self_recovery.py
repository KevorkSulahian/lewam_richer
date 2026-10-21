"""Matched fixed-endpoint action learning from ordinary versus verified recovery data."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.self_recovery import RUN_ID, paired_gate, validate_trace
from lewam.rich_supervision.recovery_fitting import qualifying_records, sample_batch, latent_anchor
from lewam.rich_supervision.finetuning import SOURCE_POLICY, SOURCE_SHA256
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.splits import content_hash,validate_split


def main():
    import h5py
    import hdf5plugin
    import torch
    from lewam.eval.loaders import load_lewam
    from lewam.models.lewam import build_model
    from lewam.rich_supervision.reproducibility import rng_scope,state_hash,atomic_torch_save
    from lewam.rich_supervision.transforms import stable_seed
    from scripts.train_lewam import _IMG_MEAN,_IMG_STD
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--storage',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);args=p.parse_args()
    manifest=json.loads(args.manifest.read_text())
    assert manifest['run_id']==RUN_ID and manifest['updates']==1280 and manifest['recovery_batch']==16
    assert manifest['learning_rate']==1e-5 and manifest['frozen_encoder'] and manifest['anchor_weight']==1.
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    feasibility=args.storage/'results/rich_supervision/modal'/RUN_ID/'self_recovery_v2/feasibility'
    verified=json.loads((args.storage/manifest['verification_relative_path']).read_text())
    assert file_sha256(args.storage/manifest['verification_relative_path'])==manifest['verification_sha256']
    assert verified['status']=='passed' and paired_gate(verified['records'])['passed']
    assert file_sha256(feasibility/'summary.json')==verified['summary_sha256']
    selected=qualifying_records(verified['records'])
    assert [(r['label'],r['trace_sha256']) for r in selected]==[tuple(r) for r in manifest['accepted_traces']]
    split=json.loads((args.storage/'q/q-prepare-20261019-v4/split.json').read_text());validate_split(split)
    assert manifest['split_sha256']==split['sha256']
    assert file_sha256(args.storage/'datasets/toolhang.h5')==split['dataset_sha256']
    source=args.storage/'checkpoints'/SOURCE_POLICY
    assert file_sha256(source/'lewam_best.pt')==SOURCE_SHA256
    torch.set_num_threads(8);torch.set_num_interop_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    teacher,config=load_lewam(SOURCE_POLICY);teacher=teacher.cuda().eval().requires_grad_(False)
    initial={k:v.detach().cpu().clone() for k,v in teacher.state_dict().items()}
    mean=torch.tensor(config['action_mean']);std=torch.tensor(config['action_std'])
    assert (config['history_len'],config['history_stride'],config['num_actions_pred'],config['num_states_pred'],config['goal_type'])==(2,1,10,1,'none')
    fingerprint=json.loads((args.storage/'decomp/toolhang/source_fingerprint.json').read_text())
    pixels_path=args.storage/'decomp/toolhang/pixels.npy'
    assert file_sha256(pixels_path)==fingerprint['decoded_sha256']
    pixels=np.load(pixels_path,mmap_mode='r')
    def encode(images,chw):
        parts=[]
        with torch.no_grad():
            for start in range(0,len(images),128):
                batch=torch.from_numpy(np.array(images[start:start+128],copy=True))
                if not chw:batch=batch.permute(0,3,1,2)
                batch=batch.cuda().float()/255
                features=teacher.encode((batch-_IMG_MEAN.cuda())/_IMG_STD.cuda())
                parts.append(features.cpu())
        return torch.cat(parts)
    inventory={r['episode_id']:r for r in split['episodes']}
    pools={'train':[],'validation':[],'recovery':[]};cache_start=time.monotonic()
    with h5py.File(args.storage/'datasets/toolhang.h5','r') as h:
        for partition in ('train','validation'):
            for episode_id in split['partitions'][partition]:
                row=inventory[episode_id];offset,length=row['offset'],row['length']
                targets=torch.from_numpy(np.asarray(h['action'][offset:offset+length-1])).float()
                pools[partition].append(dict(identity=episode_id,features=encode(pixels[offset:offset+length],True),
                    actions=(targets-mean)/std))
        for row in selected:
            assert row['episode_id'] in split['partitions']['train']
            path=feasibility/f"{row['label']}.npz";assert file_sha256(path)==row['trace_sha256']
            with np.load(path) as trace:
                assert validate_trace(trace,True)
                # Start a new history at the first post-disturbance observation.
                frames=np.concatenate([trace['rgb'][4:],trace['post_final_rgb'][None]])
                targets=torch.from_numpy(trace['actions'][4:]).float()
                pools['recovery'].append(dict(identity=row['label'],features=encode(frames,False),actions=(targets-mean)/std))
    atomic_torch_save(pools,out/'features.pt')
    atomic_json(out/'cache.json',dict(status='passed',seconds=time.monotonic()-cache_start,
        sha256=file_sha256(out/'features.pt'),counts={k:len(v) for k,v in pools.items()},
        actual_action_rows={k:sum(len(e['actions']) for e in v) for k,v in pools.items()},
        semantics='Native frozen encoder, native center crop/normalization, exact source actions; no intervention targets'))
    def to_device(batch):return tuple(x.cuda() for x in batch)
    validation,_=sample_batch(pools['validation'],np.random.default_rng(71007),512)
    validation=to_device(validation)
    def validate(model):
        model.eval();values=[]
        with torch.no_grad():
            for i in range(0,512,64):
                batch=tuple(x[i:i+64] for x in validation)
                with rng_scope(stable_seed(7,i,'recovery-validation-flow'),'cuda'):
                    loss,_=model.loss(*batch);values.append(float(loss))
            history,pad=validation[0][:16],validation[1][:16]
            with rng_scope(771007,'cuda'):noise=model.sample_action_noise(16,'cuda',torch.Generator(device='cuda').manual_seed(771007))
            prediction=model.predict_actions(history,pad,action_noise=noise)
            target=teacher.predict_actions(history,pad,action_noise=noise)
        return dict(action_loss=float(np.mean(values)),decoded_action_normalized_rms=float((prediction-target).square().mean().sqrt()))
    outcomes=[];registry={'run_id':RUN_ID,'candidates':{}};shared_initial=None;shared_trace=None
    for arm in ('ordinary','recovery'):
        tick=time.monotonic();stage=out/arm;stage.mkdir()
        with rng_scope(7,'cuda'):model=build_model(config).cuda()
        model.load_state_dict(initial,strict=True)
        for name,param in model.named_parameters():param.requires_grad_(not name.startswith('encoder.'))
        parameters=[p for p in model.parameters() if p.requires_grad]
        names=[n for n,p in model.named_parameters() if p.requires_grad]
        optimizer=torch.optim.AdamW(parameters,lr=manifest['learning_rate'],weight_decay=1e-4)
        first=validate(model)
        if shared_initial is not None:assert first==shared_initial
        shared_initial=first;atomic_json(stage/'initial_validation.json',first)
        history=[];gradients=[];common=hashlib.sha256();full=hashlib.sha256()
        for step in range(manifest['updates']):
            ordinary,ordinary_ids=sample_batch(pools['train'],np.random.default_rng(stable_seed(7,step,'ordinary-batch')),64)
            anchor_batch=to_device(tuple(x[:16] for x in ordinary))
            if arm=='recovery':
                recovery,recovery_ids=sample_batch(pools['recovery'],np.random.default_rng(stable_seed(7,step,'recovery-batch')),16)
                batch=tuple(torch.cat([a[:48],b]) for a,b in zip(ordinary,recovery));ids=ordinary_ids[:48]+recovery_ids
            else:batch,ids=ordinary,ordinary_ids
            common.update(content_hash(ordinary_ids[:48]).encode());full.update(content_hash(ids).encode())
            batch=to_device(batch);model.train();model.encoder.eval();optimizer.zero_grad(set_to_none=True)
            with rng_scope(stable_seed(7,step,'matched-fit-flow'),'cuda'):base,_=model.loss(*batch)
            with rng_scope(stable_seed(7,step,'shared-ordinary-anchor'),'cuda'):anchor=latent_anchor(model,teacher,anchor_batch)
            loss=base+manifest['anchor_weight']*anchor;loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            optimizer.step();gradients.append(dict(step=step,base=float(base.detach()),anchor=float(anchor.detach()),gradient_norm=float(norm)))
            if (step+1)%256==0:
                metrics=validate(model);history.append(dict(block=(step+1)//256,updates=step+1,validation=metrics))
                atomic_json(stage/'history.json',history);atomic_json(stage/'gradients.json',gradients)
                print(json.dumps({'arm':arm,'updates':step+1,**metrics}),flush=True)
        final={k:v.detach().cpu() for k,v in model.state_dict().items()}
        assert all(torch.equal(value,final[name]) for name,value in initial.items() if name.startswith('encoder.'))
        assert any(not torch.equal(value,final[name]) for name,value in initial.items() if not name.startswith('encoder.'))
        if shared_trace is not None:assert common.hexdigest()==shared_trace
        shared_trace=common.hexdigest()
        policy=f'self_recovery_{arm}_{RUN_ID}';checkpoint=args.storage/'checkpoints'/policy;checkpoint.mkdir(exist_ok=False)
        atomic_torch_save(final,checkpoint/'lewam_best.pt')
        (checkpoint/'lewam_config.json').write_bytes((source/'lewam_config.json').read_bytes())
        provenance=dict(protocol='FT_from_P',arm=arm,fit_partition='train',split_sha256=split['sha256'],
            initial_checkpoint_sha256=SOURCE_SHA256,normalization_source='unchanged_P_checkpoint',
            pretraining_evaluation_overlap=True,test_evaluated=False,manifest_sha256=file_sha256(args.manifest))
        atomic_json(checkpoint/'ft_run.json',provenance)
        reloaded,_=load_lewam(policy);assert state_hash(reloaded.state_dict())==state_hash(final)
        entry=dict(policy=policy,sha256=file_sha256(checkpoint/'lewam_best.pt'),config_sha256=file_sha256(checkpoint/'lewam_config.json'),
            updates=manifest['updates'],encoder_exact=True,initial_state_sha256=state_hash(initial),trainable_names=names,
            common_ordinary_trace_sha256=common.hexdigest(),full_trace_sha256=full.hexdigest(),seconds=time.monotonic()-tick,
            initial_validation=first,final_validation=history[-1]['validation'])
        registry['candidates'][arm]=entry;outcomes.append(entry)
        atomic_json(out/'checkpoints.json',registry)
        del optimizer,model,reloaded;torch.cuda.empty_cache()
    atomic_json(out/'summary.json',dict(status='passed',run_id=RUN_ID,outcomes=outcomes,
        fit_manifest_sha256=file_sha256(args.manifest),source_sha256=file_sha256(Path(__file__)),test_evaluated=False))


if __name__=='__main__':main()
