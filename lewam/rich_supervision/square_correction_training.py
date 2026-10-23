"""Matched native fitting: every ordinary start plus a fixed supplementary stream."""
from pathlib import Path
import json,math
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from .square_training import Experiment
from .square_corrections import FIT_SEED,ANCHOR_BATCH,EXTRA_BATCH,output_root,source_root,SOURCE_SHA,CONFIG_SHA
from .datasets import QTrajectoryDataset
from .transforms import stable_seed
from .provenance import file_sha256

def concatenate(base,extra):
    assert len(base)==len(extra)==8
    return tuple(torch.cat([a,b],dim=0) for a,b in zip(base,extra))

class Matched:
    def __init__(self,storage,arm,experiment=None):
        from lewam.train.datasets import TrajectoryDataset,get_start_indices
        self.arm=arm;self.e=e=Experiment(storage) if experiment is None else experiment;e.hook.remove();e.captured.clear()
        source=source_root(storage);assert file_sha256(source/'lewam_best.pt')==SOURCE_SHA and file_sha256(source/'lewam_config.json')==CONFIG_SHA
        config=json.loads((source/'lewam_config.json').read_text());assert config==e.model_cfg
        e.model.load_state_dict(torch.load(source/'lewam_best.pt',map_location='cuda',weights_only=True),strict=True)
        self.optimizer=torch.optim.AdamW(e.model.parameters(),lr=1e-5,weight_decay=1e-4)
        prepared=output_root(storage)/'prepared';self.manifest=json.loads((prepared/'manifest.json').read_text());assert self.manifest['status']=='passed'
        for name,row in self.manifest['files'].items():assert file_sha256(prepared/name)==row['sha256']
        assert self.manifest['source_statistics_sha256']==file_sha256(e.prepared/'action_statistics.json')
        native=e.datasets['train']
        if arm=='control':
            selected=np.load(prepared/'control_starts.npy');indices=torch.searchsorted(native.frame_starts,torch.tensor(selected))
            assert torch.equal(native.frame_starts[indices],torch.tensor(selected))
            assert torch.isin(indices,native.possible_starts).all()
            self.extra=TrajectoryDataset(e.frames,e.actions,native.frame_starts,native.ep_starts,native.frames_to_terminal,indices,2,1,10,1,5,'none',10)
            self.bank=e.bank
        elif arm=='corrective':
            import h5py
            with h5py.File(prepared/'corrections.h5','r') as h:raw=np.asarray(h['action'])
            actions=((torch.from_numpy(raw).float()-torch.tensor(e.stats['action_mean']))/torch.tensor(e.stats['action_std'])).half()
            frames=torch.from_numpy(np.load(prepared/'pixels.npy'));starts,firsts,terminal=get_start_indices(str(prepared/'corrections.h5'),5)
            selected=np.load(prepared/'eligible_starts.npy');indices=torch.searchsorted(starts,torch.tensor(selected))
            assert torch.equal(starts[indices],torch.tensor(selected))
            self.extra=TrajectoryDataset(frames,actions,starts,firsts,terminal,indices,2,1,10,1,5,'none',10)
            self.bank=np.load(prepared/'crop_bank.npy')
        else:raise ValueError(arm)
        self.steps=math.ceil(len(native)/ANCHOR_BATCH)
        self.extra_order=np.random.default_rng(stable_seed(FIT_SEED,'square-correction-extra')).permutation(len(self.extra))

    def loaders(self,epoch):
        e=self.e;order=np.random.default_rng(stable_seed(FIT_SEED,epoch,'square-correction-anchor')).permutation(len(e.datasets['train']))
        kwargs=dict(shuffle=False,num_workers=4,pin_memory=True,prefetch_factor=2)
        base=QTrajectoryDataset(e.datasets['train'],e.bank,seed=FIT_SEED,epoch=epoch,training=True)
        extra=QTrajectoryDataset(self.extra,self.bank,seed=FIT_SEED,epoch=epoch,training=True)
        stream=(epoch*self.steps*EXTRA_BATCH+np.arange(self.steps*EXTRA_BATCH))%len(self.extra)
        extra_indices=self.extra_order[stream]
        return (DataLoader(Subset(base,order.tolist()),batch_size=ANCHOR_BATCH,**kwargs),
                DataLoader(Subset(extra,extra_indices.tolist()),batch_size=EXTRA_BATCH,**kwargs),order,extra_indices)

    def validate(self):
        from .reproducibility import rng_scope
        sums={};seen=0;self.e.model.eval()
        with torch.no_grad():
            for step,(batch,_) in enumerate(self.e.loader('validation',0)[0]):
                with rng_scope(stable_seed(FIT_SEED,step,'square-correction-validation'),'cuda'):
                    _,terms,n=self.e.native.run_batch(batch,self.e.model,None,self.e.sigreg,self.e.cfg,'cuda',False)
                for k,v in terms.items():
                    if np.isfinite(v):sums[k]=sums.get(k,0)+v*n
                seen+=n
        assert seen==4390
        return {k:v/seen for k,v in sums.items()}
