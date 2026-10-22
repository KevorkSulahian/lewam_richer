"""Native full-model Square training with matched RNG/crops and isolated geometry gradients."""
from pathlib import Path
import importlib
import json
import os
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Subset
from .square import *
from .provenance import file_sha256,atomic_json
from .reproducibility import rng_scope,state_hash,rng_state,atomic_torch_save
from .splits import validate_split,content_hash
from .datasets import QTrajectoryDataset
from .transforms import stable_seed


def configure():
    torch.set_num_threads(8);torch.set_num_interop_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():raise RuntimeError('Square fitting requires the bounded GPU worker')


class Experiment:
    def __init__(self,storage):
        from hydra import initialize_config_dir,compose
        from lewam.models.module import SIGReg
        from lewam.train.datasets import get_start_indices,TrajectoryDataset
        self.native=importlib.import_module('scripts.train_lewam')
        configure();self.storage=Path(storage);self.prepared=prepared_root(storage)
        self.manifest=json.loads((self.prepared/'manifest.json').read_text());assert self.manifest['status']=='passed'
        for name,row in self.manifest['files'].items():assert file_sha256(self.prepared/name)==row['sha256'],name
        self.split=json.loads((self.prepared/'split.json').read_text());validate_split(self.split)
        self.stats=json.loads((self.prepared/'action_statistics.json').read_text())
        assert self.stats['split_sha256']==self.split['sha256']==self.manifest['split_sha256']
        with initialize_config_dir(version_base='1.3',config_dir=str(Path(__file__).resolve().parents[2]/'configs/train')):
            self.cfg=compose(config_name='tc',overrides=[f'dataset_path={self.prepared/"square.h5"}',
                f'run_name={RUN_ID}',f'seed={FIT_SEED}',f'train.epochs={PASSES}','data.load_in_ram=false'])
        import h5py
        with h5py.File(self.prepared/'square.h5','r') as h:self.raw=np.asarray(h['action'])
        self.actions=((torch.from_numpy(self.raw).float()-torch.tensor(self.stats['action_mean']))/torch.tensor(self.stats['action_std'])).half()
        # Explicit read-only source copies in host RAM; no feature caching in this from-scratch study.
        self.frames=torch.from_numpy(np.load(self.prepared/'pixels.npy'))
        self.bank=np.load(self.prepared/'crop_bank.npy');self.geometry=torch.from_numpy(np.load(self.prepared/'geometry.npy'))
        starts,firsts,terminal=get_start_indices(str(self.prepared/'square.h5'),5)
        inventory={e['episode_id']:e for e in self.split['episodes']};self.datasets={}
        for partition in ('train','validation'):
            allowed=torch.tensor([inventory[k]['offset'] for k in self.split['partitions'][partition]])
            indices=torch.nonzero(torch.isin(firsts,allowed)).flatten()
            self.datasets[partition]=TrajectoryDataset(self.frames,self.actions,starts,firsts,terminal,indices,2,1,10,1,5,'none',10)
        assert len(self.datasets['train'])==self.manifest['train_eligible_rows']
        rows=self.datasets['train'].frame_starts[self.datasets['train'].possible_starts].numpy()
        assert torch.isfinite(self.geometry[rows]).all()
        self.geometry_mean=self.geometry[rows].mean(0);self.geometry_std=self.geometry[rows].std(0).clamp_min(.05)
        self.model_cfg={**self.native.model_config(self.cfg,7), 'action_mean':self.stats['action_mean'],'action_std':self.stats['action_std']}
        with rng_scope(FIT_SEED,'cuda'):self.model=self.native.build_model(self.model_cfg).cuda()
        self.model.encoder.crop_size=None
        with rng_scope(1042,'cuda'):self.head=nn.Sequential(nn.Linear(192,128),nn.SiLU(),nn.Linear(128,12)).cuda()
        self.initial_model=state_hash(self.model.state_dict());self.initial_head=state_hash(self.head.state_dict())
        self.optimizer=torch.optim.AdamW([{'params':list(self.model.parameters()),'lr':1e-4,'name':'native'},
            {'params':list(self.head.parameters()),'lr':1e-3,'name':'geometry'}],weight_decay=1e-4)
        self.sigreg=SIGReg().cuda();self.encoder=list(self.model.encoder.named_parameters())
        self.captured=[];self.hook=self.model.encoder.register_forward_hook(lambda m,x,y:self.captured.append(y))
        self.group_indices=[[i for i,(name,_) in enumerate(self.encoder) if not name.startswith('projector.')],
                            [i for i,(name,_) in enumerate(self.encoder) if name.startswith('projector.')]]

    def loader(self,partition,epoch):
        native=self.datasets[partition];training=partition=='train'
        wrapped=QTrajectoryDataset(native,self.bank,seed=FIT_SEED,epoch=epoch,training=training)
        order=epoch_order(len(native),epoch) if training else np.arange(len(native))
        return DataLoader(Subset(wrapped,order.tolist()),batch_size=BATCH_SIZE,shuffle=False,num_workers=4,
                          pin_memory=True,prefetch_factor=2,generator=torch.Generator().manual_seed(stable_seed(FIT_SEED,epoch,partition))),order

    def forward(self,batch,meta,epoch,step,training):
        self.captured.clear()
        with rng_scope(stable_seed(FIT_SEED,epoch if training else 0,step,'square-native' if training else 'square-validation'),'cuda'):
            base,terms,count=self.native.run_batch(batch,self.model,None,self.sigreg,self.cfg,'cuda',training)
        assert len(self.captured)==1 and len(self.captured[0])==3*count
        if count==1:
            # Native logging uses unbiased std, undefined for a one-row final batch.
            # Population std is zero here; the native training objective is unchanged.
            terms['zstd']=0.0
        current=self.captured[0][:2*count].reshape(count,2,-1)[:,-1]
        target=self.geometry[meta['row']].cuda();assert torch.isfinite(target).all()
        prediction=self.head(current);target_scaled=(target-self.geometry_mean.cuda())/self.geometry_std.cuda()
        aux=torch.nn.functional.smooth_l1_loss(prediction,target_scaled)
        decoded=prediction*self.geometry_std.cuda()+self.geometry_mean.cuda()
        terms.update(geometry_loss=float(aux.detach()),translation_mae_cm=float((decoded[:,:6]-target[:,:6]).detach().abs().mean())*10)
        return base,aux,terms,count

    def update(self,batch,meta,epoch,step,arm):
        self.model.train();self.head.train();self.optimizer.zero_grad(set_to_none=True)
        base,aux,terms,count=self.forward(batch,meta,epoch,step,True)
        base.backward(retain_graph=True)
        params=[p for _,p in self.encoder];heads=list(self.head.parameters())
        gradients=torch.autograd.grad(aux,params+heads,allow_unused=True)
        norms=[]
        for group in self.group_indices:
            bn=sum((params[i].grad.detach().float().square().sum() for i in group if params[i].grad is not None),torch.zeros((),device='cuda')).sqrt()
            an=sum((gradients[i].detach().float().square().sum() for i in group if gradients[i] is not None),torch.zeros((),device='cuda')).sqrt()
            norms.append((float(bn),float(an)))
        coefficient=min([1.]+[.1*bn/max(an,1e-12) for bn,an in norms])
        if arm=='location':
            for parameter,gradient in zip(params,gradients):
                if gradient is not None:
                    if parameter.grad is None:parameter.grad=torch.zeros_like(parameter)
                    parameter.grad.add_(gradient,alpha=coefficient)
        for parameter,gradient in zip(heads,gradients[len(params):]):parameter.grad=gradient
        # A detached diagnostic head must not alter vanilla's native clipping factor.
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.,error_if_nonfinite=True)
        head_norm=torch.nn.utils.clip_grad_norm_(heads,1.,error_if_nonfinite=True)
        self.optimizer.step();self.captured.clear()
        assert np.isfinite([*terms.values(),coefficient,float(norm)]).all()
        receipt=dict(epoch=epoch+1,batch=step,rows=meta['row'].tolist(),coefficient=coefficient,
                     base_encoder_norm=norms[0][0],raw_aux_encoder_norm=norms[0][1],
                     base_projector_norm=norms[1][0],raw_aux_projector_norm=norms[1][1],
                     applied_aux=arm=='location',preclip_norm=float(norm),head_preclip_norm=float(head_norm))
        assert all(coefficient*an<=.100001*bn+1e-10 for bn,an in norms)
        return terms,count,receipt

    def validate(self):
        self.model.eval();self.head.eval();loader,_=self.loader('validation',0);sums={};seen=0
        with torch.no_grad():
            for step,(batch,meta) in enumerate(loader):
                _,_,terms,count=self.forward(batch,meta,0,step,False)
                for key,value in terms.items():
                    if np.isfinite(value):sums[key]=sums.get(key,0)+value*count
                seen+=count
        self.captured.clear()
        return {key:value/seen for key,value in sums.items()},seen
