"""Check saved correction pixels against native snapshot restoration; no actions."""
import os
os.environ.setdefault("MUJOCO_GL","egl")
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np,h5py
from lewam.rich_supervision.square_runtime import SquareRuntime
from scripts.rich.audit_square_failures import restore_snapshot
a=ROOT.parent/"artifacts/research_v2"
inv=json.loads((a/"action_history_native_v1/inventory.json").read_text())
selected=[r for r in inv if r["source"]=="corrective"][:6]
checks=[]
with h5py.File(ROOT.parent/"artifacts/square/source/demo_v15.hdf5","r") as h:
 runtime=SquareRuntime(json.loads(h["data"].attrs["env_args"]))
 runtime.step=lambda *a,**k:(_ for _ in ()).throw(RuntimeError("No actions"))
 try:
  for r in selected:
   d=h["data"][r["episode_id"]];runtime.reset(d.attrs["model_file"],d["states"][0])
   with np.load(a/"information_cache_inputs_v1"/(r["case_id"]+".npz")) as z:
    for step in [r["first_start"],r["last_start_exclusive"]-1]:
     restore_snapshot(runtime.env.env,z["states"][step])
     recorded=z["pixels"][step];actual=runtime.image()
     assert recorded.shape==actual.shape
     checks.append(dict(case=r["case_id"],step=step,mae=float(np.abs(recorded.astype(float)-actual).mean())))
 except BaseException:
  (a/"fresh_failure_coverage_v1/correction_render_checks.json").write_text(json.dumps(checks,indent=2))
  raise
 finally:runtime.close()
errors=np.array([r["mae"] for r in checks])
result=dict(checks=checks,passed=bool(np.median(errors)<5 and np.mean(errors<8)>=.9),median_mae=float(np.median(errors)))
(a/"fresh_failure_coverage_v1/correction_render_checks.json").write_text(json.dumps(result,indent=2)+"\n")
assert result["passed"],result
print(json.dumps(result))
