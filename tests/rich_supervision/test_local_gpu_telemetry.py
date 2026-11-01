import importlib.util,subprocess
from pathlib import Path

def module():
    path=Path(__file__).resolve().parents[2]/'scripts/rich/local_gpu_telemetry.py'
    spec=importlib.util.spec_from_file_location('telemetry_test',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def test_wsl_fallback_without_shell_path(monkeypatch):
    m=module();monkeypatch.setattr(m.shutil,'which',lambda _:None);monkeypatch.setattr(m.Path,'is_file',lambda _:True)
    calls=[]
    def run(cmd,**kw):calls.append(cmd);return subprocess.CompletedProcess(cmd,0,'0 %, 800 MiB, 40\n','')
    monkeypatch.setattr(m.subprocess,'run',run)
    assert m.read_gpu_telemetry()['gpu_status']=='available'
    assert calls[0][0]=='/usr/lib/wsl/lib/nvidia-smi'

def test_missing_binary_nonfatal(monkeypatch):
    m=module();monkeypatch.setattr(m.shutil,'which',lambda _:None);monkeypatch.setattr(m.Path,'is_file',lambda _:False)
    assert m.read_gpu_telemetry()['gpu_status']=='unavailable'

def test_probe_timeout_nonfatal(monkeypatch):
    m=module();monkeypatch.setattr(m.shutil,'which',lambda _:'/bin/fake')
    def run(*a,**kw):raise subprocess.TimeoutExpired('fake',10)
    monkeypatch.setattr(m.subprocess,'run',run)
    assert m.read_gpu_telemetry()['gpu_status']=='unavailable'

def test_binary_removed_after_lookup_nonfatal(monkeypatch):
    m=module();monkeypatch.setattr(m.shutil,'which',lambda _:'/bin/fake')
    def run(*a,**kw):raise FileNotFoundError('fake')
    monkeypatch.setattr(m.subprocess,'run',run)
    assert m.read_gpu_telemetry()['gpu_status']=='unavailable'
