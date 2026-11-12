"""Terminal receipt for the exact continuation worker, even on preflight errors."""
import argparse,json,os,time
from pathlib import Path
from weight_space_repair.native import configure
from weight_space_repair.enriched_oracle_continuation import run
from weight_space_repair.wsp_io import atomic_json
p=argparse.ArgumentParser();p.add_argument('contract');p.add_argument('terminal');a=p.parse_args()
started=time.monotonic()
try:
 configure();result=run(a.contract)
 atomic_json(Path(a.terminal),dict(status=result['status'],exit_code=0,pid=os.getpid(),seconds=time.monotonic()-started))
except BaseException as exc:
 atomic_json(Path(a.terminal),dict(status='stopped_no_retry',exit_code=1,pid=os.getpid(),seconds=time.monotonic()-started,error=f'{type(exc).__name__}: {exc}'))
 raise
