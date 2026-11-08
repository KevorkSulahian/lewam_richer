"""LeWAM adapter for counted practice snapshots/rollouts. Imported lazily by a run.

Constructing this adapter does not construct a model/environment or run inference.
The setup generator never calls it. Fresh confirmation belongs to the separate
locked evaluator, not the editor's practice service.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .checkpoints import load_state_dict,sha256_file
from .wsp_store import WeightStore,PatchLimits
from .wsp_io import atomic_json

_CONFIGURED=False


class NativeBackend:
    def __init__(self, *, checkpoint, checkpoint_sha256, config, config_sha256,
                 catalog, output, editable, limits, patch=None, dataset=None,
                 dataset_sha256=None, maximum_episode_seconds=90):
        self.checkpoint=Path(checkpoint);self.sha=checkpoint_sha256
        self.config=Path(config);self.config_sha=config_sha256
        self.catalog=catalog;self.output=Path(output);self.editable=editable;self.limits=limits
        self.patch=Path(patch) if patch is not None else None
        self.dataset=Path(dataset) if dataset else None;self.dataset_sha=dataset_sha256
        self.seconds=maximum_episode_seconds;self.models=None

    def _load(self):
        global _CONFIGURED
        if sha256_file(self.checkpoint)!=self.sha or sha256_file(self.config)!=self.config_sha:
            raise ValueError("source/config hash mismatch")
        if self.models is not None:
            return
        from lewam.models.lewam import build_model
        from .native import configure
        if not _CONFIGURED:
            configure();_CONFIGURED=True
        self.cfg=json.loads(self.config.read_text())
        store=WeightStore(self.checkpoint,expected_sha256=self.sha,editable=self.editable,
                          limits=PatchLimits(**self.limits))
        if self.patch is not None:
            store.import_patch(self.patch)
        self.models={}
        for name in ("original","edited"):
            model=build_model(self.cfg).cuda().eval().requires_grad_(False)
            state={key:(store.load_original(key) if name=="original" else store.load(key)) for key in store.names}
            model.load_state_dict(state,strict=True);self.models[name]=model

    def __call__(self, request):
        self._load()
        labels=("original","edited") if request["model"]=="both" else (request["model"],)
        # Adapter output is deliberately single-use even if called without ForwardService.
        directory=self.output/f"request_{len(list(self.output.glob('request_*'))) if self.output.exists() else 0:04d}"
        directory.mkdir(parents=True,exist_ok=False)
        result={}
        for case_id in request["case_ids"]:
            row=self.catalog[case_id]
            if row["partition"]!="practice" or row["kind"]!=request["kind"]:
                raise ValueError("adapter refuses non-practice/wrong-kind inputs")
            result[case_id]={}
            if request["kind"]=="snapshot":
                from .llm_ready import encode_history
                from .wsp_attention import capture_attention,summarize_attention
                path=Path(row["trace"])
                if sha256_file(path)!=row["trace_sha256"]:
                    raise ValueError("trace hash mismatch")
                with np.load(path) as trace:
                    step=int(row["step"])
                    ids=np.flatnonzero(trace["replan_step"]==step)
                    if len(ids)!=1:
                        raise ValueError("snapshot is not an actual unique replan")
                    noise=torch.from_numpy(trace["noise"][int(ids[0]):int(ids[0])+1]).cuda()
                    for label in labels:
                        model=self.models[label]
                        z,pad=encode_history(model,trace["rgb"],step,self.cfg)
                        with torch.inference_mode():
                            if request.get("capture_attention"):
                                with capture_attention(model,max_calls=len(model.blocks)*model.n_flow_steps) as maps:
                                    chunk=model.predict_actions(z,pad,action_noise=noise)
                                tensors={f"b{r['block']}_f{r['flow_call']}":r["probabilities"].numpy() for r in maps}
                                save=directory/f"{case_id}_{label}_attention.npz"
                                np.savez_compressed(save,**tensors)
                                attention=dict(path=str(save),sha256=sha256_file(save),
                                    result_array=str(save.relative_to(self.output)),
                                    summary=summarize_attention(maps,model.token_indices))
                            else:
                                chunk=model.predict_actions(z,pad,action_noise=noise);attention=None
                        from lewam.eval.policy import history_steps
                        hist_ids=[s for s in history_steps(step,self.cfg["history_len"],self.cfg["history_stride"]) if s>=0]
                        array_file=directory/f"{case_id}_{label}_snapshot.npz"
                        np.savez_compressed(array_file,z_history=z.cpu().numpy(),history_pad=pad.cpu().numpy(),
                            action_noise=noise.cpu().numpy(),action_chunk=chunk.cpu().numpy(),rgb_history=trace["rgb"][hist_ids])
                        result[case_id][label]=dict(action_chunk=chunk.cpu().tolist(),attention=attention,
                            result_array=str(array_file.relative_to(self.output)),array_sha256=sha256_file(array_file),
                            observation="same RGB/history/flow noise; independently encoded for each model")
            else:
                import h5py
                from lewam.rich_supervision.square_runtime import SquareRuntime
                from .native import rollout
                if self.dataset is None or sha256_file(self.dataset)!=self.dataset_sha:
                    raise ValueError("native metadata dataset missing or changed")
                state_path=Path(row["state"]);xml_path=Path(row["xml"])
                if (sha256_file(state_path)!=row["state_file_sha256"]
                        or sha256_file(xml_path)!=row["xml_file_sha256"]):
                    raise ValueError("practice initialization file changed")
                with h5py.File(self.dataset) as h:
                    metadata=json.loads(h["data"].attrs["env_args"])
                runtime=SquareRuntime(metadata,seed=row["case"]["environment_seed"])
                try:
                    for label in labels:
                        result[case_id][label]=rollout(self.models[label],self.cfg,runtime,
                            xml_path.read_text(),np.load(state_path),row["case"],directory/f"{case_id}_{label}",
                            maximum_seconds=self.seconds)
                finally:
                    runtime.close()
        if sha256_file(self.checkpoint)!=self.sha:
            raise ValueError("source checkpoint changed")
        atomic_json(directory/"result.json",result)
        return result
