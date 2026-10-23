"""Fast CPU-only checks against the actual protected native dataset constructor."""
from pathlib import Path
import argparse,json,sys,tempfile
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.square_corrections import *
from lewam.rich_supervision.provenance import atomic_json,file_sha256

def main():
    import h5py,torch
    from lewam.train.datasets import get_start_indices,TrajectoryDataset
    from lewam.rich_supervision.datasets import QTrajectoryDataset
    p=argparse.ArgumentParser();p.add_argument('--storage',type=Path,required=True);a=p.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/'synthetic.h5'
        with h5py.File(path,'w') as h:h['ep_offset']=[0,16];h['ep_len']=[16,16]
        starts,firsts,terminal=get_start_indices(str(path),5)
        frames=torch.arange(32,dtype=torch.uint8)[:,None,None,None].expand(32,3,224,224)
        actions=torch.arange(32,dtype=torch.float32)[:,None].expand(32,7)/32
        wanted=torch.tensor([2,10,16,26]);indices=torch.searchsorted(starts,wanted)
        native=TrajectoryDataset(frames,actions,starts,firsts,terminal,indices,2,1,10,1,5,'none',10)
        bank=np.full((32,4,2),11,np.uint8);wrapped=QTrajectoryDataset(native,bank,seed=7,epoch=0,training=True)
        checks=[]
        for j,row in enumerate(wanted.tolist()):
            batch,meta=wrapped[j];end=15 if row<16 else 31;first=0 if row<16 else 16
            assert batch[0].shape==(2,3,202,202) and batch[4].shape==(1,3,202,202)
            assert int(batch[0][0,0,0,0])==max(first,row-1) and int(batch[0][1,0,0,0])==row
            assert int(batch[4][0,0,0,0])==row+5 and batch[5].tolist()==[1.]
            valid=min(10,end-row);assert batch[3].sum()==valid
            assert torch.equal(batch[2][:valid],actions[row:row+valid]) and not batch[2][valid:].any()
            assert batch[1].tolist()==([True,False] if row==first else [False,False])
            assert meta['row']==row and meta['frame_rows'].tolist()==[max(first,row-1),row,row+5]
            checks.append(dict(row=row,history=meta['frame_rows'][:2].tolist(),valid_action_targets=valid,future=row+5))
    exposure=np.zeros(6144,np.int32)
    for epoch in range(20):
        order,extra=fit_schedule(17180,6144,epoch);assert len(order)==len(np.unique(order))==17180
        assert len(extra)==358*16;np.add.at(exposure,extra,1)
    assert exposure.min()>=18 and exposure.max()-exposure.min()<=1
    out=output_root(a.storage)/'contracts';out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/'summary.json',dict(status='passed',native_sample_checks=checks,anchor_starts_per_pass=17180,passes=20,updates_per_arm=7160,
        largest_correction_pool=6144,minimum_extra_exposure=int(exposure.min()),maximum_extra_exposure=int(exposure.max()),
        cpu_only=True,model_inference_calls=0,new_training_updates=0,helper_sha256=file_sha256(ROOT/'lewam/rich_supervision/square_corrections.py')))
    print((out/'summary.json').read_text(),flush=True)
if __name__=='__main__':main()
