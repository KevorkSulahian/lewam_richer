"""Materialize exactly three fixed model-weight interpolations and verify reload."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.improvements import RUN_ID,BLENDS,blend_state
from lewam.rich_supervision.matched import verify_checkpoint,CHECKPOINTS
from lewam.rich_supervision.provenance import atomic_json,file_sha256


def main():
    import torch
    from lewam.models.lewam import build_model
    from lewam.eval.loaders import load_lewam
    from lewam.rich_supervision.reproducibility import atomic_torch_save,state_hash
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True);args=p.parse_args()
    _,base,_=verify_checkpoint(args.storage,'frozen');_,tuned,_=verify_checkpoint(args.storage,'staged')
    config=json.loads((base/'lewam_config.json').read_text())
    assert config==json.loads((tuned/'lewam_config.json').read_text())
    a=torch.load(base/'lewam_best.pt',map_location='cpu',weights_only=True)
    b=torch.load(tuned/'lewam_best.pt',map_location='cpu',weights_only=True)
    model=build_model(config);names={n for n,_ in model.named_parameters()}
    root=args.storage/'results/rich_supervision/modal'/RUN_ID/'improvements'
    root.mkdir(parents=True,exist_ok=True);registry={'run_id':RUN_ID,'source_sha256':CHECKPOINTS['frozen'],'candidates':{}}
    for name,alpha in BLENDS.items():
        policy=f'improve_{name}_{RUN_ID}';folder=args.storage/'checkpoints'/policy;folder.mkdir(exist_ok=False)
        blended=blend_state(a,b,names,alpha);model.load_state_dict(blended,strict=True)
        atomic_torch_save(blended,folder/'lewam_best.pt');atomic_json(folder/'lewam_config.json',config)
        ft=json.loads((tuned/'ft_run.json').read_text());ft.update(arm=name,blend_alpha=alpha)
        atomic_json(folder/'ft_run.json',ft)
        loaded,_=load_lewam(policy);assert state_hash(loaded.state_dict())==state_hash(blended)
        registry['candidates'][name]={'policy':policy,'alpha':alpha,'sha256':file_sha256(folder/'lewam_best.pt'),
            'state_sha256':state_hash(blended),'tuned_source_sha256':CHECKPOINTS['staged'],'strict_reload':True}
    atomic_json(root/'checkpoints.json',registry);print(json.dumps(registry,indent=2))


if __name__=='__main__':main()
