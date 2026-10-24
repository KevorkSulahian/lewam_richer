"""Stop and verify explicit owned Modal apps, including already-stopped apps."""
import json,subprocess,sys,time

_STATE_CODE='''import asyncio,sys
from modal.client import _Client
from modal_proto import api_pb2
async def main():
 c=await _Client.from_env()
 r=await c.stub.AppGetLifecycle(api_pb2.AppGetLifecycleRequest(app_id=sys.argv[1]))
 print(api_pb2.AppState.Name(r.lifecycle.app_state))
asyncio.run(main())
'''


def stop_owned_apps(app_ids):
    ids=sorted(set(app_ids));assert ids and all(x.startswith('ap-') for x in ids)
    states={}
    for app in ids:
        def state():return subprocess.check_output([sys.executable,'-c',_STATE_CODE,app],text=True,timeout=60).strip()
        if state()!='APP_STATE_STOPPED':
            result=subprocess.run([sys.executable,'-m','modal','app','stop',app,'--yes'],timeout=60)
            if result.returncode:assert state()=='APP_STATE_STOPPED','App stop failed'
        states[app]=state();assert states[app]=='APP_STATE_STOPPED'
    for _ in range(20):
        rows=json.loads(subprocess.check_output([sys.executable,'-m','modal','container','list','--json'],text=True,timeout=60))
        if not [r for r in rows if r['app_id'] in ids]:return states
        time.sleep(1)
    raise RuntimeError('Owned containers remain visible')
