"""Persistent CPU tensor kernel in a private, networkless bubblewrap namespace.

Only the runtime, minimal kernel implementation, selected checkpoint and private
work directory are mounted. Python restrictions implement the research protocol;
namespace isolation is the filesystem/network boundary. No inference API here.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import selectors
import shutil
import subprocess
import sys

from .wsp_io import atomic_json

_MODULES=("__init__.py","proposals.py","checkpoints.py","wsp_io.py","wsp_store.py","wsp_kernel.py")
_FORBIDDEN={"backward","autograd","optim","optimizer","requires_grad_","requires_grad","set_grad_enabled",
            "enable_grad","exec","eval","compile","__import__","globals","locals",
            "getattr","setattr","delattr","vars","open","input","exit","quit","nn","jit",
            "load","save","load_state_dict","load_library","from_file","fromfile","memmap",
            "system","popen","subprocess","socket","ctypes","cuda","multiprocessing"}


def check_code(code):
    tree=ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module or ""]
            if any(n not in {"torch","numpy","math"} for n in names):
                raise ValueError("kernel imports are restricted to torch, numpy and math")
            if isinstance(node,ast.ImportFrom) and any(a.name in _FORBIDDEN or a.name.startswith('_')
                                                      for a in node.names):
                raise ValueError("prohibited import alias")
        if isinstance(node,ast.Attribute) and (node.attr.startswith("_") or node.attr in _FORBIDDEN):
            raise ValueError(f"prohibited kernel attribute: {node.attr}")
        if isinstance(node,ast.Name) and (node.id.startswith("_") or node.id in _FORBIDDEN-{"load"}):
            raise ValueError(f"prohibited kernel name: {node.id}")
    return tree


class PersistentKernel:
    def __init__(self, checkpoint, output, *, python, expected_sha256, editable, limits,
                 code_runs=300, cell_timeout=900, memory_gib=8, output_characters=10000):
        if any(type(v) is not int or v < 1 for v in (code_runs,cell_timeout,memory_gib,output_characters)):
            raise ValueError("positive integer kernel resource limits required")
        self.checkpoint=Path(checkpoint).resolve(); self.output=Path(output).resolve()
        self.python=Path(python).absolute(); self.limit=code_runs; self.timeout=cell_timeout
        self.memory=memory_gib; self.characters=output_characters; self.calls=0; self.process=None
        self.submission=None
        self.bootstrap=dict(expected_sha256=expected_sha256, editable=list(editable), limits=vars(limits))

    def _start(self):
        if not shutil.which("bwrap"):
            raise RuntimeError("bubblewrap missing; no unsandboxed fallback")
        self.output.mkdir(parents=True, exist_ok=False, mode=0o700)
        work=self.output/"work";work.mkdir(mode=0o700)
        atomic_json(work/"bootstrap.json", self.bootstrap)
        runtime=self.python.parent.parent
        interpreter_root=self.python.resolve().parent.parent
        package=Path(__file__).parent
        command=["bwrap","--unshare-all","--die-with-parent","--new-session","--clearenv",
            "--ro-bind","/usr","/usr","--ro-bind","/lib","/lib","--ro-bind","/lib64","/lib64",
            "--proc","/proc","--dev","/dev","--tmpfs","/tmp",
            "--dir","/model","--ro-bind",str(self.checkpoint),"/model/current.pt",
            "--ro-bind",str(runtime),"/runtime","--bind",str(work),"/work",
            "--dir","/suite","--dir","/suite/weight_space_repair"]
        if interpreter_root != Path("/usr"):
            # uv's venv link uses a version alias beside the resolved interpreter.
            # Mount only its interpreter collection, never the user's home.
            runtime_parent=interpreter_root.parent
            command += ["--ro-bind",str(runtime_parent),str(runtime_parent)]
        for name in _MODULES:
            command += ["--ro-bind",str(package/name),f"/suite/weight_space_repair/{name}"]
        for key,value in dict(PATH="/runtime/bin:/usr/bin", HOME="/tmp", PYTHONPATH="/suite",
                OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="").items():
            command += ["--setenv",key,value]
        command += ["--chdir","/work","--","/runtime/bin/python","-u","-m",
                    "weight_space_repair.wsp_kernel","--worker",str(self.memory),str(self.characters)]
        atomic_json(self.output/"launch.json",dict(command=command,protocol="CPU tensor analysis only",
            original_read_only=True, network_namespace="unshared", secret_environment="cleared"))
        self.stderr=(self.output/"stderr.log").open("w")
        self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,
                                      text=True,start_new_session=True)
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout,selectors.EVENT_READ)
            if not selector.select(self.timeout):
                self.close()
                raise TimeoutError("kernel startup limit; no retry")
        ready=self.process.stdout.readline()
        if not ready or json.loads(ready).get("status")!="kernel_ready":
            self.close()
            raise RuntimeError("kernel startup failed; inspect stderr, no fallback")
        atomic_json(self.output/"ready.json",json.loads(ready))

    def start(self):
        if self.process is None:
            self._start()
        elif self.process.poll() is not None:
            raise RuntimeError("kernel ended; no restart")

    def run(self, code):
        check_code(code)
        if self.calls >= self.limit:
            raise ValueError("kernel code-run budget exhausted")
        if self.process is None:
            self._start()
        if self.process.poll() is not None:
            raise RuntimeError("kernel ended; inspect receipt, no automatic restart")
        self.calls+=1
        path=self.output/f"cell_{self.calls:04d}.json"
        receipt=dict(status="dispatched",code=code,code_sha256=hashlib.sha256(code.encode()).hexdigest())
        atomic_json(path,receipt)
        try:
            self.process.stdin.write(json.dumps(dict(code=code))+"\n");self.process.stdin.flush()
            with selectors.DefaultSelector() as selector:
                selector.register(self.process.stdout,selectors.EVENT_READ)
                if not selector.select(self.timeout):
                    raise TimeoutError("kernel cell wall-time limit")
            line=self.process.stdout.readline()
            if not line:
                raise RuntimeError("kernel exited without a result")
            result=json.loads(line)
            if result.get("ok"):
                from .wsp_store import WeightStore,PatchLimits
                submission=(self.output/"work"/result["submission"]).resolve()
                if not submission.is_relative_to((self.output/"work").resolve()):
                    raise ValueError("submission escaped private work directory")
                verifier=WeightStore(self.checkpoint,expected_sha256=self.bootstrap["expected_sha256"],
                    editable=self.bootstrap["editable"],limits=PatchLimits(**self.bootstrap["limits"]))
                verifier.import_patch(submission)
                self.submission=submission
            atomic_json(path,{**receipt,"status":"completed",**result})
            return result
        except BaseException as exc:
            atomic_json(path,{**receipt,"status":"failed_no_retry", "error":f"{type(exc).__name__}: {exc}"})
            self.close()
            raise

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait(timeout=10)
            self.process.stdin.close();self.process.stdout.close();self.stderr.close()

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()


def worker(memory_gib, characters):
    resource.setrlimit(resource.RLIMIT_AS,(memory_gib*1024**3,)*2)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_FSIZE,(512*1024**2,)*2)
    import torch
    import numpy as np
    from .wsp_store import PatchLimits,WeightStore
    torch.set_num_threads(1);torch.set_grad_enabled(False)
    config=json.loads(Path("/work/bootstrap.json").read_text())
    store=WeightStore(Path("/model/current.pt"),expected_sha256=config["expected_sha256"],
                      editable=config["editable"],limits=PatchLimits(**config["limits"]))
    def read_result(name):
        root=Path("/work/forward").resolve()
        path=(root/name).resolve()
        if not path.is_relative_to(root) or path.suffix!=".npz" or path.stat().st_size>512*1024**2:
            raise ValueError("only bounded forward-result NPZ arrays are readable")
        with np.load(path,allow_pickle=False) as arrays:
            return {key:arrays[key].copy() for key in arrays.files}
    def kernel_info():
        interfaces=[line.split(':')[0].strip() for line in Path('/proc/net/dev').read_text().splitlines()[2:]]
        return dict(gradients_enabled=torch.is_grad_enabled(),network_interfaces=interfaces,
            original_writable=os.access('/model/current.pt',os.W_OK),
            host_auth_visible=Path('/home/hero/.codex/auth.json').exists())
    namespace=dict(torch=torch,np=np,NAMES=store.names,load=store.load,load_original=store.load_original,
                   save_edit=store.save_edit,drop_edit=store.drop_edit,edited=store.edited,
                   read_result=read_result,kernel_info=kernel_info)
    print(json.dumps(dict(status="kernel_ready",tensor_count=len(store.names),**kernel_info())),flush=True)
    counter=0
    for line in sys.stdin:
        counter+=1
        output=io.StringIO()
        previous={name:value.clone() for name,value in store._edits.items()}
        try:
            request=json.loads(line);tree=check_code(request["code"])
            with contextlib.redirect_stdout(output),contextlib.redirect_stderr(output):
                # Only trusted harness code invokes exec/eval; user AST forbids them.
                if tree.body and isinstance(tree.body[-1],ast.Expr):
                    body=ast.Module(body=tree.body[:-1],type_ignores=[])
                    exec(compile(body,"<wsp-cell>","exec"),namespace)
                    value=eval(compile(ast.Expression(tree.body[-1].value),"<wsp-result>","eval"),namespace)
                    if value is not None:
                        print(repr(value))
                else:
                    exec(compile(tree,"<wsp-cell>","exec"),namespace)
            manifest=store.export(Path(f"/work/submission_{counter:04d}"))
            result=dict(ok=True,output=output.getvalue()[:characters],truncated=len(output.getvalue())>characters,
                        submission=f"submission_{counter:04d}",stats=manifest["stats"])
        except BaseException as exc:
            store._edits=previous
            result=dict(ok=False,output=output.getvalue()[:characters],error=f"{type(exc).__name__}: {exc}")
        print(json.dumps(result,allow_nan=False),flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("worker is launched only by PersistentKernel")
    worker(int(sys.argv[2]),int(sys.argv[3]))
