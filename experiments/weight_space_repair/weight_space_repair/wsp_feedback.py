"""Compact, physically grounded feedback over the numerically qualified adapter.

All full raw results remain saved. Geometry is reconstructed from saved states
with sim.forward, not additional actions or model inference.
"""
from __future__ import annotations

import json
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import torch

from .checkpoints import sha256_file
from .wsp_native import NativeBackend
from .wsp_io import atomic_json


@contextmanager
def capture_edit_activations(model):
    """Full numerical features needed for directional edits; return no hook replacement."""
    captured={};handles=[]
    modules=dict(model.named_modules())
    def save(name,value):
        calls=captured.setdefault(name,[])
        if len(calls)>=model.n_flow_steps:
            raise ValueError('unexpected repeated activation calls')
        calls.append(value.detach().cpu().clone().numpy())
    try:
        for i in range(len(model.blocks)):
            for suffix in ('mlp_action.3','out_action'):
                name=f'blocks.{i}.{suffix}'
                def before(_module,args,*,n=name):
                    save(n+'.input',args[0])
                def after(_module,args,output,*,n=name):
                    save(n+'.output',output)
                handles.append(modules[name].register_forward_pre_hook(before))
                handles.append(modules[name].register_forward_hook(after))
            name=f'blocks.{i}'
            def block(_module,args,output,*,n=name):
                save(n+'.output',output)
            handles.append(modules[name].register_forward_hook(block))
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def summarize_saved_episode(trace_path,outcome,catalog_row,metadata):
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from scripts.rich.audit_fresh_failure_coverage import extract
    trace_path=Path(trace_path)
    if sha256_file(trace_path)!=outcome['trace_sha256']:
        raise ValueError('trajectory changed before feedback construction')
    runtime=SquareRuntime(metadata,seed=catalog_row['case']['environment_seed'])
    try:
        runtime.reset(Path(catalog_row['xml']).read_text(),np.load(catalog_row['state']),
                      seed=catalog_row['case']['environment_seed'])
        task=runtime.env.env
        initial_z=float(task.sim.data.body_xpos[task.obj_body_id['SquareNut'],2])
        with np.load(trace_path) as trace:
            states=trace['states'];actions=trace['actions']
            post=np.concatenate((states[1:],trace['final_state'][None]))
        features=extract(runtime,post,initial_z)
        if bool(features['flags'][:,3].any())!=outcome['success']:
            raise ValueError('native outcome and reconstructed state success disagree')
        ids=np.unique(np.linspace(0,len(actions)-1,3,dtype=int))
        from lewam.rich_supervision.square_failure import classify
        return dict(native_success=outcome['success'],steps=outcome['steps'],
            descriptive_failure_category=classify(features['flags'],features['height'],features['near']),
            max_raise_cm=float(features['height'].max()*100),
            stage_counts={str(stage):int(count) for stage,count in zip(*np.unique(features['stage'],return_counts=True))},
            ever_flags=features['flags'].any(0).tolist(),
            geometry_units='nut-minus-peg XYZ and hand-minus-nut XYZ in meters; tilt and symmetry-aware yaw in degrees',
            samples=[dict(post_action_index=int(i),stage=str(features['stage'][i]),
                geometry=features['geometry'][i].tolist(),flags=features['flags'][i].tolist(),
                executed_action=actions[i].tolist()) for i in ids],
            flags_order=['grasp_proxy','on_peg','hand_retreat','native_success'],
            action_dimensions='OSC xyz translation, xyz rotation, gripper; clipped commands, not physical displacement')
    finally:
        runtime.close()


class FeedbackBackend(NativeBackend):
    def __call__(self,request):
        if request['kind']=='snapshot' and len(request['case_ids'])>1:
            combined={}
            for case_id in request['case_ids']:
                combined.update(self({**request,'case_ids':[case_id]}))
            return combined
        if request['kind']=='snapshot':
            self._load()
            # Both policies are captured independently during the same counted calls.
            from contextlib import ExitStack
            with ExitStack() as stack:
                activations={label:stack.enter_context(capture_edit_activations(self.models[label]))
                             for label in (('original','edited') if request['model']=='both' else (request['model'],))}
                result=super().__call__(request)
        else:
            activations={}
            result=super().__call__(request)
        # NativeBackend serializes dispatches and uses sequential request directories.
        directory=sorted(self.output.glob('request_*'))[-1]
        compact={}
        metadata=None
        if request['kind']=='rollout':
            import h5py
            with h5py.File(self.dataset) as h:
                metadata=json.loads(h['data'].attrs['env_args'])
        for case_id,models in result.items():
            compact[case_id]={}
            for label,row in models.items():
                if request['kind']=='snapshot':
                    entry=dict(result_array=row['result_array'],array_sha256=row['array_sha256'],
                        array_keys=['z_history','history_pad','action_noise','action_chunk','rgb_history'],
                        scope='prediction at shared pixels/noise; not a rollout outcome')
                    if row['attention']:
                        entry['attention']=dict(result_array=row['attention']['result_array'],
                            sha256=row['attention']['sha256'],
                            method='reconstructed from executed Q/K and masks; one array per block/flow call')
                    save=directory/f'{case_id}_{label}_activations.npz'
                    arrays={f'{name}__flow_{i}':array for name,calls in activations[label].items()
                            for i,array in enumerate(calls)}
                    np.savez_compressed(save,**arrays)
                    entry['activation_result_array']=str(save.relative_to(self.output))
                    entry['activation_sha256']=sha256_file(save)
                    entry['activation_scope']='block residuals, action output-projection inputs/outputs and final action-MLP linear inputs/outputs at all flow steps'
                else:
                    path=directory/f'{case_id}_{label}'/'trace.npz'
                    entry=summarize_saved_episode(path,row,self.catalog[case_id],metadata)
                    entry.update(trace_result_array=str(path.relative_to(self.output)),
                                 trace_sha256=row['trace_sha256'])
                compact[case_id][label]=entry
        atomic_json(directory/'feedback.json',compact)
        return compact

