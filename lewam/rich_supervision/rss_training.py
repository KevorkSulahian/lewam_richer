"""Native LeWAM loss plus optional ordinary-data behavior preservation.

All native source files stay untouched. The balanced control is an explicitly
documented IWR-style flow-loss adaptation, not a reproduction of the IWR policy.
"""
from contextlib import contextmanager
from pathlib import Path
import json,math
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader,Subset
from .square_training import Experiment
from .square_corrections import source_root,SOURCE_SHA,CONFIG_SHA
from .rss_study import output_root
from .rss_fitting import *
from .datasets import QTrajectoryDataset
from .provenance import file_sha256
from .reproducibility import rng_scope,state_hash
from .transforms import frame_crop_bank


def freeze_running_statistics(model):
    for module in model.modules():
        if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.eval()


def bn_state(model):
    return {k:v for k,v in model.state_dict().items() if k.endswith(('running_mean','running_var','num_batches_tracked'))}


@contextmanager
def balanced_mse(model,base_count,extra_count):
    original=model._masked_mse
    def weighted(pred,target,valid):
        per=((pred-target).square().mean(-1)*valid).sum(-1)/valid.sum(-1).clamp_min(1)
        assert len(per)==base_count+extra_count
        return .5*per[:base_count].mean()+.5*per[base_count:].mean()
    model._masked_mse=weighted
    try:yield
    finally:del model._masked_mse


class Supplementary(Dataset):
    def __init__(self,native,cases,*,seed,epoch,steps):
        self.native=native;self.cases=cases;self.seed=seed;self.epoch=epoch;self.steps=steps
    def __len__(self):return self.steps*EXTRA_BATCH
    def __getitem__(self,position):
        global_position=self.epoch*len(self)+position
        case,u,occurrence=supplementary_event(global_position,len(self.cases),self.seed)
        key,indices=self.cases[case];selected=int(indices[min(len(indices)-1,int(u*len(indices)))])
        batch=list(self.native[selected]);start=int(self.native.possible_starts[selected]);row=int(self.native.frame_starts[start])
        # Offsets are keyed by paired source event, not unequal global HDF5 rows.
        # Thus matching A/B/C/D events use the same crop offsets on their own images.
        bank=frame_crop_bank('rss-event-crops-v1',key,occurrence)
        offsets=[bank[stable_seed(self.seed,self.epoch,global_position,slot,'rss-extra-crop')%4] for slot in range(3)]
        pixels=[]
        for frame,(top,left) in zip(list(batch[0])+list(batch[4]),offsets):pixels.append(frame[...,top:top+202,left:left+202].contiguous())
        batch[0]=torch.stack(pixels[:2]);batch[4]=torch.stack(pixels[2:])
        return tuple(batch),dict(row=row,index=selected,case=case,case_id=key,event=global_position,crop_offsets=torch.tensor(offsets))


class RSSExperiment:
    def __init__(self,storage,arm,seed,weight=0):
        self.key=fit_key(arm,seed,weight);self.arm=arm;self.seed=seed;self.weight=weight;self.storage=Path(storage)
        self.root=output_root(storage);self.prepared=self.root/'preparation-v1'
        self.manifest=json.loads((self.prepared/'manifest.json').read_text());assert self.manifest['status']=='passed'
        self.e=e=Experiment(storage);e.hook.remove();e.captured.clear()
        assert self.manifest['source_statistics_sha256']==file_sha256(e.prepared/'action_statistics.json')
        assert file_sha256(source_root(storage)/'lewam_best.pt')==SOURCE_SHA
        assert file_sha256(source_root(storage)/'lewam_config.json')==CONFIG_SHA
        original=torch.load(source_root(storage)/'lewam_best.pt',map_location='cpu',weights_only=True)
        e.model.load_state_dict(original,strict=True);e.model.encoder.crop_size=None
        self.initial_state=state_hash(e.model.state_dict());self.initial_bn=state_hash(bn_state(e.model))
        self.optimizer=torch.optim.AdamW(e.model.parameters(),lr=1e-5,weight_decay=1e-4)
        self.teacher=None
        if weight:
            self.teacher=e.native.build_model(e.model_cfg).cuda().eval();self.teacher.load_state_dict(original,strict=True)
            self.teacher.encoder.crop_size=None
            for parameter in self.teacher.parameters():parameter.requires_grad_(False)
        self.steps=math.ceil(len(e.datasets['train'])/BASE_BATCH)
        kind=source_arm(arm)
        if kind=='ordinary':
            self.extra=e.datasets['train'];first=self.extra.ep_starts[self.extra.possible_starts].numpy()
            self.cases=[(key,np.flatnonzero(first==entry['offset'])) for key,entry in sorted((r['episode_id'],r) for r in e.split['episodes'] if r['episode_id'] in e.split['partitions']['train'])]
        else:
            from lewam.train.datasets import H5Frames,TrajectoryDataset,get_start_indices
            import h5py
            path=self.prepared/(kind+'.h5');assert file_sha256(path)==self.manifest['files'][path.name]['sha256']
            selected=np.load(self.prepared/(kind+'_eligible_starts.npy'))
            with h5py.File(path,'r') as h:raw=np.asarray(h['action'])
            normalized=((torch.from_numpy(raw).float()-torch.tensor(e.stats['action_mean']))/torch.tensor(e.stats['action_std'])).half()
            starts,first,terminal=get_start_indices(str(path),5);indices=torch.searchsorted(starts,torch.tensor(selected))
            assert torch.equal(starts[indices],torch.tensor(selected))
            self.extra=TrajectoryDataset(H5Frames(str(path),'pixels'),normalized,starts,first,terminal,indices,2,1,10,1,5,'none',10)
            inventory=json.loads((self.prepared/(kind+'_inventory.json')).read_text())
            self.cases=[]
            for row in sorted(inventory,key=lambda r:r['takeover_id']):
                locations=np.searchsorted(selected,row['eligible_starts'])
                assert np.array_equal(selected[locations],row['eligible_starts'])
                self.cases.append((row['takeover_id'],locations))
        assert self.cases and all(len(indices)>0 for _,indices in self.cases)

    def loaders(self,epoch):
        order=anchor_order(len(self.e.datasets['train']),self.seed,epoch)
        base=QTrajectoryDataset(self.e.datasets['train'],self.e.bank,seed=self.seed,epoch=epoch,training=True)
        extra=Supplementary(self.extra,self.cases,seed=self.seed,epoch=epoch,steps=self.steps)
        kwargs=dict(shuffle=False,num_workers=2,pin_memory=True,prefetch_factor=2)
        return DataLoader(Subset(base,order.tolist()),batch_size=BASE_BATCH,**kwargs),DataLoader(extra,batch_size=EXTRA_BATCH,**kwargs),order

    def preservation_loss(self,base,epoch,step):
        if self.teacher is None:return next(self.e.model.parameters()).new_zeros(())
        e=self.e;model=e.model;count=len(base[0]);assert e.model_cfg['goal_type']=='none'
        prior=model.training;model.eval()
        try:
            pixels=base[0].cuda().float().reshape(-1,3,202,202)
            pixels=(pixels/255-e.native._IMG_MEAN.cuda())/e.native._IMG_STD.cuda()
            current=model.encode(pixels).reshape(count,2,-1)
            with torch.no_grad():reference=self.teacher.encode(pixels).reshape(count,2,-1)
            with rng_scope(stable_seed(self.seed,epoch,step,'rss-preserve'),'cuda'):
                target=base[2].cuda().float();noise=torch.randn_like(target)
                tau=model._sample_flow_time(count,model.flow_alpha_act,'cuda')
                noisy=torch.lerp(noise,target,tau[:,None,None])
            clean=torch.zeros(count,model.n_clean_actions,7,device='cuda')
            states=torch.zeros(count,model.n_state_tokens,model.z_dim,device='cuda');one=torch.ones(count,device='cuda')
            args=(base[1].cuda(),clean,noisy,states,tau,one)
            prediction,_=model.forward_mot(current,*args)
            with torch.no_grad():teacher,_=self.teacher.forward_mot(reference,*args)
            return model._masked_mse(prediction,teacher,base[3].cuda())
        finally:
            model.train(prior);freeze_running_statistics(model)

    def objective(self,base,extra,epoch,step):
        e=self.e;e.model.train();freeze_running_statistics(e.model)
        batch=tuple(torch.cat([x,y],dim=0) for x,y in zip(base,extra));assert len(batch)==8
        with rng_scope(stable_seed(self.seed,epoch,step,'rss-native'),'cuda'):
            if self.arm=='balanced':
                with balanced_mse(e.model,len(base[0]),len(extra[0])):loss,terms,n=e.native.run_batch(batch,e.model,None,e.sigreg,e.cfg,'cuda',True)
            else:loss,terms,n=e.native.run_batch(batch,e.model,None,e.sigreg,e.cfg,'cuda',True)
        preservation=self.preservation_loss(base,epoch,step)
        total=loss+self.weight*preservation
        terms.update(preserve=float(preservation.detach()),total=float(total.detach()))
        return total,terms,n
