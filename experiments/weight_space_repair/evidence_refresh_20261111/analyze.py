"""Audit every saved discovery trajectory; no simulator/model/API execution."""
import json
from pathlib import Path
import numpy as np
from weight_space_repair.grasp_loss_evidence import summarize_trace
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_io import atomic_json

here=Path(__file__).resolve().parent;repo=here.parents[2];art=repo.parent/'artifacts/research_v2'
roots=dict(original=art/'weight_space_repair_discovery_20261108_v1',rich=art/'weight_space_repair_new_rich_discovery_20261108_v1')
out=art/'grasp_loss_evidence_20261111_v1';out.mkdir(exist_ok=False)
atomic_json(out/'design.json',dict(status='frozen_before_metric_readout',population='all32 saved discovery traces,16 shared physical initializations',
    event='first3-sample grasp-proxy loss after any >=4cm rise; sensitivity2/6cm',window_actions=10,
    timing='post-action stage rows; pre-event metrics end at t-1',dt_seconds=.05,
    inference=0,simulator_actions=0,api_calls=0,paid_usd=0))
rows=[];hashes={};windows={}
for source,root in roots.items():
    completion=json.loads((root/'completion.json').read_text())
    assert completion['status']=='complete'
    records_path=root/'records.json';records=json.loads(records_path.read_text())
    assert sha256_file(records_path)==completion['records_sha256'] and len(records)==16
    for p in [root/'completion.json',records_path]:hashes[str(p)]=sha256_file(p)
    for r in records:
        i=r['index'];episode=root/'episodes'/f'{i:03d}'
        trace=episode/'trace.npz';stages=episode/'stages.npz'
        for p,key in [(trace,'trace_sha256'),(stages,'stages_sha256')]:
            assert sha256_file(p)==r[key];hashes[str(p)]=r[key]
        with np.load(trace,allow_pickle=False) as z:a=z['actions']
        with np.load(stages,allow_pickle=False) as z:f,h,g=z['flags'],z['height'],z['geometry']
        summary=summarize_trace(a,f,h,g)
        assert summary['success']==r['success'] and summary['steps']==r['steps']
        row=dict(source=source,index=i,category=r['category'],trace_sha256=r['trace_sha256'],
                 stages_sha256=r['stages_sha256'],**summary);rows.append(row)
        if summary['event']:
            e=summary['event']['action'];start=max(0,e-20);end=min(len(a),e+21)
            windows[f'{source}_{i:03d}']=dict(action_index=np.arange(start,end).tolist(),
                actions=a[start:end].tolist(),flags=f[start:end].astype(int).tolist(),
                height_cm=(h[start:end]*100).tolist(),geometry=g[start:end].tolist())
metrics=['pre_gripper_mean','pre_open_command_count','hand_nut_xy_before_cm','hand_nut_xy_change_pre_cm',
         'nut_peg_xy_before_cm','nut_tilt_before_deg','object_xy_speed_pre_cm_s','hand_xy_speed_pre_cm_s',
         'relative_xy_speed_pre_cm_s','translation_command_pre_mean_norm','rotation_command_pre_mean_norm']
groups={}
for source in roots:
 for success in (False,True):
    group=[r for r in rows if r['source']==source and r['success']==success];eligible=[r for r in group if r['event']]
    groups[f'{source}_{"success" if success else "failure"}']=dict(trajectories=len(group),eligible=len(eligible),
        metrics={key:dict(median=float(np.median(v)),min=float(min(v)),max=float(max(v)))
          for key in metrics if (v:=[r['event'][key] for r in eligible])})
result=dict(status='complete',rows=rows,groups=groups,physical_initializations=16,trajectories=32,
    interpretation='Descriptive, outcome-conditioned discovery; no causal or training-method claim',
    input_hashes=hashes,simulator_actions=0,model_predictions=0,api_calls=0,paid_usd=0)
atomic_json(out/'results.json',result);atomic_json(out/'windows.json',windows)
atomic_json(here/'results.json',result)
atomic_json(here/'readback.json',dict(source_input_files=len(hashes),source_input_hashes_verified=True,
   trajectories=32,physical_initializations=16,raw_output=str(out),results_sha256=sha256_file(out/'results.json'),
   analyzer_sha256=sha256_file(__file__),metric_code_sha256=sha256_file(repo/'experiments/weight_space_repair/weight_space_repair/grasp_loss_evidence.py'),
   simulator_actions=0,api_calls=0,model_predictions=0,paid_usd=0))
print(json.dumps(groups,indent=2))
