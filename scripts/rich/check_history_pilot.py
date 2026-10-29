"""Bounded local train-mode/resource and six-action simulator engineering check."""
import os, sys, json, time, signal
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from scripts.rich.research_program import write_new
from lewam.rich_supervision.provenance import file_sha256
OUT=ROOT.parent/'artifacts/research_v2/history_pilot_engineering_v1'


def run():
    import numpy as np
    import torch
    from types import SimpleNamespace
    from lewam.rich_supervision.history_pilot_data import PilotData
    from lewam.rich_supervision.history_pilot import epoch_schedule
    from lewam.rich_supervision.action_history_model import ActionHistoryLeWAM
    from lewam.rich_supervision.action_history_policy import ActionHistoryPolicy
    from lewam.rich_supervision.research_program import resolve_config
    from lewam.rich_supervision.reproducibility import state_hash
    from lewam.train.utils import _IMG_MEAN,_IMG_STD
    from lewam.models.module import SIGReg
    torch.set_num_threads(4);torch.set_num_interop_threads(4)
    torch.manual_seed(7);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assets=ROOT.parent/'artifacts/research_v2/information_cache_inputs_v1'
    cfg=json.loads((assets/'lewam_config.json').read_text())
    model=ActionHistoryLeWAM(resolve_config(cfg,{'id':'history_pilot'}),7).cuda()
    model.native.load_state_dict(torch.load(assets/'lewam_best.pt',map_location='cpu',weights_only=True),strict=True)
    model.native.encoder.crop_size=None
    initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    initial_hash=state_hash(initial)
    data=PilotData(ROOT.parent,cfg)
    executed=0
    try:
        scheduled=epoch_schedule(len(data.rows['ordinary']),len(data.rows['corrective']),4,7,0)
        oi,ci=scheduled[0]
        start=time.monotonic();ordinary=data('ordinary',oi);ordinary_load=time.monotonic()-start
        start=time.monotonic();corrective=data('corrective',ci);corrective_load=time.monotonic()-start
        # Explicit zero tensors model the two FP32 Adam moment arrays, without an
        # optimizer step or invented optimizer state. Profile reports this fact.
        slots=[(torch.zeros_like(p),torch.zeros_like(p)) for p in model.parameters() if p.requires_grad]
        slot_bytes=sum(a.numel()*a.element_size()+b.numel()*b.element_size() for a,b in slots)
        sigreg=SIGReg().cuda();model.train();timings=[]
        torch.cuda.reset_peak_memory_stats()
        for repeat in range(3):
            model.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.monotonic()
            for offset,batch in enumerate((ordinary,corrective)):
                torch.manual_seed(7+offset)
                loss,_=model.loss_terms(batch,sigreg=sigreg)
                assert torch.isfinite(loss);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            assert model.action_projection.weight.grad.abs().sum()>0
            torch.cuda.synchronize();timings.append(time.monotonic()-start)
        peak=torch.cuda.max_memory_allocated()
        model.zero_grad(set_to_none=True)
        # Train mode updates BN buffers. Restore the entire source state before
        # simulator engineering; no native parameters were optimized.
        for name,p in model.named_parameters():
            torch.testing.assert_close(p.detach().cpu(),initial[name],rtol=0,atol=0)
        model.load_state_dict(initial,strict=True);model.eval()
        assert state_hash(model.state_dict())==initial_hash
        start=time.monotonic()
        torch.save(dict(model=initial,modeled_adam_moments=[(a.cpu(),b.cpu()) for a,b in slots]),OUT/'engineering_snapshot.pt')
        save_seconds=time.monotonic()-start
        del slots
        write_new(OUT/'profile.json',dict(ordinary_load_seconds=ordinary_load,corrective_load_seconds=corrective_load,
            ordinary_indices=oi,corrective_indices=ci,rich_train_mode_seconds=timings,
            modeled_adam_moment_bytes=slot_bytes,peak_allocated_bytes=peak,
            snapshot_bytes=(OUT/'engineering_snapshot.pt').stat().st_size,snapshot_seconds=save_seconds,
            batch_size_per_source=4,optimizer_updates=0,source_state_restored=True,
            limitations=['Only first shuffled batch per source; loading is not a population throughput estimate',
              'Two zero moment tensors per trainable parameter model Adam memory; optimizer kernels not timed',
              'Three train-mode forward/backward/clip repetitions; first warmup; no data augmentation']))
        policy=ActionHistoryPolicy(model,cfg,frameskip=5,action_dim=7,num_exec_actions=2,flow_seed=20261029)
        policy.set_env(SimpleNamespace(num_envs=1,action_space=SimpleNamespace(shape=(1,7))))
        episode=data.inventory[0]['episode_id'];demo=data.h5['data'][episode]
        traces=[]
        for segment,length in enumerate((4,2)):
            image=data.runtime.reset(demo.attrs['model_file'],demo['states'][0])
            policy._flush_env(0)
            assert not policy.executed.at_observation(0,0)[1].any()
            for step in range(length):
                pixels=torch.from_numpy(np.ascontiguousarray(image[11:213,11:213])).permute(2,0,1).cuda().float()[None]/255
                info={policy.view_keys[0]:(pixels-_IMG_MEAN.cuda())/_IMG_STD.cuda()}
                prediction=policy.get_action(info)
                applied=np.clip(prediction,-1,1).astype(np.float32)
                def step_one(commands):
                    nonlocal executed
                    executed+=1
                    write_new(OUT/f'action_intent_{executed}.json',dict(segment=segment,step=step,applied=commands.tolist()))
                    return data.runtime.step(commands[0])
                image,_=policy.step_and_acknowledge(step_one,applied)
                values,valid=policy.executed.at_observation(0,step+1)
                np.testing.assert_array_equal(values[-1],(applied[0]-data.mean)/data.std)
                assert valid[-1] and not policy.pending
                traces.append(dict(segment=segment,step=step,applied=applied.tolist(),history=values.tolist(),valid=valid.tolist()))
        assert executed==6 and state_hash(model.state_dict())==initial_hash
        write_new(OUT/'simulator.json',dict(actions=executed,scored_rollouts=0,source_episode=episode,
            segments=[4,2],execution_prefix=2,reset_masks_verified=True,applied_history_verified=True,traces=traces))
        write_new(OUT/'completion.json',dict(status='passed_local_engineering',policy_updates=0,
            simulator_actions=executed,scored_rollouts=0,cloud_jobs=0,source_state_sha256=initial_hash,
            files={p.name:file_sha256(p) for p in OUT.iterdir() if p.is_file()}))
    finally:
        data.close()


if __name__=='__main__':
    OUT.mkdir(exist_ok=False)
    sources=['scripts/rich/check_history_pilot.py','lewam/rich_supervision/history_pilot.py',
      'lewam/rich_supervision/history_pilot_runner.py','lewam/rich_supervision/history_pilot_data.py',
      'lewam/rich_supervision/action_history_policy.py','lewam/rich_supervision/action_history_model.py']
    write_new(OUT/'contract.json',dict(maximum_seconds=600,maximum_simulator_actions=6,
        policy_updates=0,scored_rollouts=0,cloud_jobs=0,
        sources={p:file_sha256(ROOT/p) for p in sources}))
    def timeout(*_):raise TimeoutError('Local 600-second scope exhausted')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(600)
    try:run()
    except Exception as exc:
        write_new(OUT/'failure.json',dict(error=f'{type(exc).__name__}: {exc}'));raise
    finally:signal.alarm(0)
