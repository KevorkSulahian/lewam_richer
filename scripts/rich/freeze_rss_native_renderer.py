"""Freeze auxiliary native-EGL fingerprints for existing80 physical initializations.

Original OSMesa reference hashes stay intact. All checks precede policy inference.
"""
from pathlib import Path
import argparse,json,sys,time,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.rss_study import output_root
from lewam.rich_supervision.rss_fitting import EVALUATION_DIR
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.square import array_hash


def main():
    p=argparse.ArgumentParser();p.add_argument('--storage',type=Path,required=True);a=p.parse_args()
    assert os.environ['MUJOCO_GL']==os.environ['PYOPENGL_PLATFORM']=='egl'
    import h5py
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.rich_supervision.replay import array_sha256
    from scripts.rich.diagnose_replay import controller_values,HIDDEN
    root=output_root(a.storage);fresh=root/EVALUATION_DIR;repair=root/'evaluation-repair-v1';out=repair/'native-renderer-v1'
    assert json.loads((repair/'summary.json').read_text())['status']=='passed'
    old=json.loads((repair/'osmesa/summary.json').read_text());assert old['status']=='passed' and old['cases']==80
    assert not (out/'manifest.json').exists()
    with h5py.File(a.storage/'datasets/square/ph/demo_v15.hdf5','r') as h:metadata=json.loads(h['data'].attrs['env_args'])
    rows=[r for part in ('development','confirmation') for r in json.loads((fresh/(part+'.json')).read_text())['records']]
    originals={str(p.relative_to(fresh)):file_sha256(p) for p in fresh.rglob('*') if p.is_file()}
    def check(runtime,row):
        state=np.load(fresh/row['state_file']);xml=(fresh/row['xml_file']).read_text()
        assert array_hash(state)==row['initial_state_sha256'] and file_sha256(fresh/row['xml_file'])==row['xml_sha256']
        frame=runtime.reset(xml,state,seed=row['reset_seed'])
        assert np.array_equal(runtime.state(),state)
        controller={k:array_sha256(v) for k,v in controller_values(runtime).items()}
        hidden={k:array_sha256(np.asarray(getattr(runtime.env.env.sim.data,k))) for k in HIDDEN if hasattr(runtime.env.env.sim.data,k)}
        assert controller==row['controller'] and hidden==row['hidden'] and not runtime.success()
        return frame
    records=[];tick=time.monotonic();runtime=SquareRuntime(metadata)
    try:
        for row in rows:
            frame=check(runtime,row)
            record=dict(episode_id=row['episode_id'],partition=row['partition'],initial_rgb_sha256=array_hash(frame),
                original_osmesa_rgb_sha256=row['initial_rgb_sha256'],initial_state_sha256=row['initial_state_sha256'],xml_sha256=row['xml_sha256'])
            if row['episode_id'].endswith('_000'):
                from PIL import Image
                Image.fromarray(frame).save(out/(row['partition']+'_native.png'))
                previous=json.loads((repair/'egl/summary.json').read_text())['checks']
                assert record['initial_rgb_sha256']==next(r['actual_rgb_sha256'] for r in previous if r['episode_id']==row['episode_id'])
            records.append(record);atomic_json(out/'progress.json',dict(recorded=len(records),independently_verified=0))
    finally:runtime.close()
    runtime=SquareRuntime(metadata);verified=[]
    try:
        for row,reference in zip(rows,records):
            frame=check(runtime,row);assert array_hash(frame)==reference['initial_rgb_sha256'],row['episode_id']
            verified.append(row['episode_id']);atomic_json(out/'progress.json',dict(recorded=len(records),independently_verified=len(verified)))
    finally:runtime.close()
    for name,sha in originals.items():assert file_sha256(fresh/name)==sha,name
    atomic_json(out/'manifest.json',dict(status='passed',backend='egl',cases=len(records),records=records,
        evaluation_manifest_sha256=file_sha256(fresh/'manifest.json'),original_fresh_files=originals,
        original_fresh_files_unchanged=True,independent_runtime_verification=verified,
        state_controller_hidden_exact=True,policy_inference_calls=0,optimizer_updates=0,seconds=time.monotonic()-tick,
        amendment='Auxiliary prospective native-EGL pixel fingerprints; original OSMesa hashes and physical inputs unchanged; zero policy outcomes available.'))
    print(json.dumps(dict(status='passed',backend='egl',cases=len(records),independent_runtime_cases=len(verified),seconds=time.monotonic()-tick)),flush=True)


if __name__=='__main__':main()
