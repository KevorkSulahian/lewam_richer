"""Best-effort observability: missing telemetry must never abort research work."""
import shutil,subprocess
from pathlib import Path

def read_gpu_telemetry():
    executable=shutil.which('nvidia-smi')
    if executable is None:
        fallback=Path('/usr/lib/wsl/lib/nvidia-smi')
        executable=str(fallback) if fallback.is_file() else None
    if executable is None:return dict(gpu=None,gpu_status='unavailable',gpu_error='nvidia-smi not found')
    try:
        result=subprocess.run([executable,'--query-gpu=utilization.gpu,memory.used,temperature.gpu','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
        return dict(gpu=result.stdout.strip(),gpu_status='available' if result.returncode==0 else 'unavailable',gpu_returncode=result.returncode,gpu_executable=executable)
    except (OSError,subprocess.TimeoutExpired) as exc:
        return dict(gpu=None,gpu_status='unavailable',gpu_error=f'{type(exc).__name__}: {exc}',gpu_executable=executable)

if __name__=='__main__':
    import json
    print(json.dumps(read_gpu_telemetry()))
