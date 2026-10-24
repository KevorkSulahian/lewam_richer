"""Compare CPU-reference and GPU-host renderer initialization; zero policy actions."""
from pathlib import Path
import argparse,json,sys,time,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.rss_study import output_root
from lewam.rich_supervision.rss_fitting import EVALUATION_DIR
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.square import array_hash


def main():
    p=argparse.ArgumentParser();p.add_argument('--storage',type=Path,required=True);p.add_argument('--backend',choices=['osmesa','egl'],required=True);a=p.parse_args()
    assert os.environ['MUJOCO_GL']==a.backend and os.environ['PYOPENGL_PLATFORM']==a.backend
    import h5py
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.rich_supervision.replay import array_sha256
    from scripts.rich.diagnose_replay import controller_values,HIDDEN
    root=output_root(a.storage);fresh=root/EVALUATION_DIR;out=root/'evaluation-repair-v1'/a.backend
    out.mkdir(parents=True,exist_ok=False)
    with h5py.File(a.storage/'datasets/square/ph/demo_v15.hdf5','r') as h:metadata=json.loads(h['data'].attrs['env_args'])
    # Same constructor seed and reset ordering as evaluate_rss.py.
    runtime=SquareRuntime(metadata);checks=[];tick=time.monotonic();profile=[]
    try:
        for partition in ('development','confirmation'):
            records=json.loads((fresh/(partition+'.json')).read_text())['records']
            if a.backend=='egl':records=records[:1]  # No need to redraw 80 mismatched images.
            for row in records:
                state=np.load(fresh/row['state_file']);xml=(fresh/row['xml_file']).read_text()
                image=runtime.reset(xml,state,seed=row['reset_seed'])
                controls={k:array_sha256(v) for k,v in controller_values(runtime).items()}
                hidden={k:array_sha256(np.asarray(getattr(runtime.env.env.sim.data,k))) for k in HIDDEN if hasattr(runtime.env.env.sim.data,k)}
                check=dict(episode_id=row['episode_id'],state_exact=np.array_equal(state,runtime.state()),
                    state_max_error=float(np.abs(state-runtime.state()).max()),rgb_exact=array_hash(image)==row['initial_rgb_sha256'],
                    actual_rgb_sha256=array_hash(image),expected_rgb_sha256=row['initial_rgb_sha256'],
                    controller_exact=controls==row['controller'],hidden_exact=hidden==row['hidden'],initial_success=runtime.success())
                if row is records[0]:
                    np.save(out/(partition+'_initial_rgb.npy'),image)
                    from PIL import Image
                    Image.fromarray(image).save(out/(partition+'_initial_rgb.png'))
                if a.backend=='osmesa' and len(checks)==0:
                    for _ in range(25):
                        t=time.monotonic();frame=runtime.image();profile.append(time.monotonic()-t);assert np.array_equal(frame,image)
                checks.append(check);atomic_json(out/'checks.json',checks)
    finally:runtime.close()
    passed=all(r['state_exact'] and r['rgb_exact'] and r['controller_exact'] and r['hidden_exact'] and not r['initial_success'] for r in checks)
    atomic_json(out/'summary.json',dict(status='passed' if passed else 'mismatch_measured',backend=a.backend,cases=len(checks),
        exact_matches=sum(r['rgb_exact'] for r in checks),all_states_exact=all(r['state_exact'] for r in checks),
        checks=checks,evaluation_manifest_sha256=file_sha256(fresh/'manifest.json'),optimizer_updates=0,policy_inference_calls=0,
        mean_render_seconds=float(np.mean(profile[3:])) if profile else None,seconds=time.monotonic()-tick))
    print(json.dumps(dict(backend=a.backend,cases=len(checks),passed=passed,seconds=time.monotonic()-tick)),flush=True)


if __name__=='__main__':main()
