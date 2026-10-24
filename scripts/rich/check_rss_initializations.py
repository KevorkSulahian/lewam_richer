"""Cross-runtime reset parity for fresh states; no policy or optimization."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.rss_study import output_root
from lewam.rich_supervision.rss_fitting import EVALUATION_DIR
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.square import array_hash


def main():
    import h5py
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.rich_supervision.replay import array_sha256
    from scripts.rich.diagnose_replay import controller_values,HIDDEN
    p=argparse.ArgumentParser();p.add_argument('--storage',type=Path,required=True);a=p.parse_args()
    root=output_root(a.storage)/EVALUATION_DIR;manifest=json.loads((root/'manifest.json').read_text())
    assert manifest['status']=='passed' and not (root/'cross_runtime.json').exists()
    with h5py.File(a.storage/'datasets/square/ph/demo_v15.hdf5','r') as h:metadata=json.loads(h['data'].attrs['env_args'])
    runtime=SquareRuntime(metadata);checks=[]
    try:
        for partition in ('development','confirmation'):
            path=root/(partition+'.json');assert file_sha256(path)==manifest['partitions'][partition]
            rows=json.loads(path.read_text())['records']
            for row in rows:
                state=np.load(root/row['state_file']);xml=(root/row['xml_file']).read_text()
                image=runtime.reset(xml,state,seed=row['reset_seed'])
                assert np.array_equal(state,runtime.state()) and array_hash(image)==row['initial_rgb_sha256']
                controls={k:array_sha256(v) for k,v in controller_values(runtime).items()}
                hidden={k:array_sha256(np.asarray(getattr(runtime.env.env.sim.data,k))) for k in HIDDEN if hasattr(runtime.env.env.sim.data,k)}
                assert controls==row['controller'] and hidden==row['hidden'],row['episode_id']
                assert not runtime.success()
                checks.append(row['episode_id'])
    finally:runtime.close()
    atomic_json(root/'cross_runtime.json',dict(status='passed',cases=len(checks),case_ids=checks,
        evaluation_manifest_sha256=file_sha256(root/'manifest.json'),policy_inference_calls=0,optimizer_updates=0))


if __name__=='__main__':main()
