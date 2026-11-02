"""Single-use local paired checkpoint confirmation; no fitting or cloud calls."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, file_sha256
from scripts.rich.research_program import write_new

def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contract", type=Path, required=True)
    p.add_argument("--execute-local", action="store_true")
    args = p.parse_args()
    c = json.loads(args.contract.read_text())
    assert args.execute_local and c["paid_cap_usd"] == 0
    for path, expected in c["hashes"].items():
        assert file_sha256(ROOT.parent / path) == expected, path
    import h5py, numpy as np, torch
    from lewam.rich_supervision.square_runtime import SquareRuntime
    from lewam.rich_supervision.spatial_residual import build_arm
    from lewam.rich_supervision.history_pilot_eval import evaluate_case
    from scripts.rich.diagnose_replay import controller_values, HIDDEN
    from lewam.rich_supervision.replay import array_sha256
    torch.set_num_threads(4); torch.set_num_interop_threads(4)
    torch.manual_seed(c["model_seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = ROOT.parent / c["output"]
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    write_new(out / "authorization.json", dict(contract=c, contract_sha256=file_sha256(args.contract),
        pid=os.getpid(), policy_training_updates=0, paid_jobs=0))
    runtime = None
    def status(stage, **kwargs):
        atomic_json(out/"status.json", dict(stage=stage, elapsed_seconds=time.monotonic()-start, **kwargs))
        if time.monotonic()-start > c["maximum_seconds"]:
            raise TimeoutError("Fixed wall-clock scope exhausted; preserve partial results")
    def internals(runtime):
        return dict(controller={k:array_sha256(v) for k,v in controller_values(runtime).items()},
            hidden={k:array_sha256(np.asarray(getattr(runtime.env.env.sim.data,k)))
                for k in HIDDEN if hasattr(runtime.env.env.sim.data,k)})
    try:
        assets = ROOT.parent/c["assets"]
        cfg = json.loads((assets/"lewam_config.json").read_text())
        source = torch.load(assets/"lewam_best.pt", map_location="cpu", weights_only=True)
        frozen, _ = build_arm(cfg, source, mode="pooled")
        candidate, _ = build_arm(cfg, source, mode="pooled")
        cp = torch.load(ROOT.parent/c["checkpoint"], map_location="cpu", weights_only=False)
        assert cp["cursor"] == 26600 and cp["logical_arm"] == "pooled_ordinary"
        assert cp["spec"]["identity"] == file_sha256(ROOT/c["original_contract"])
        candidate.load_state_dict(cp["model"], strict=True)
        del cp
        for model in (frozen, candidate):
            for k,v in model.native.encoder.source.state_dict().items():
                assert torch.equal(v.cpu(), source["encoder."+k]), k
            model.eval()
        assert torch.count_nonzero(frozen.native.encoder.output.weight) == 0
        assert torch.count_nonzero(frozen.native.encoder.output.bias) == 0
        with h5py.File(ROOT.parent/c["dataset"], "r") as h:
            metadata = json.loads(h["data"].attrs["env_args"])
            seen = {digest(np.asarray(d["states"][0], dtype=np.float64)) for d in h["data"].values()}
        for path in c["previous_initialization_manifests"]:
            for row in json.loads((ROOT/path).read_text())["records"]:
                seen.add(row["initial_state_sha256"])
        old_image_hashes = set()
        for path in c["previous_initialization_manifests"]:
            old_image_hashes.update(r["initial_rgb_sha256"] for r in json.loads((ROOT/path).read_text())["records"])
        records = []
        initial = out/"initializations"; initial.mkdir()
        # Prepare and lock ALL starts before any inference. No outcome-dependent replacement.
        for i in range(c["initializations"]):
            seed = c["constructor_seed_base"]+i
            runtime = SquareRuntime(metadata, seed=seed)
            try:
                raw = runtime.state()
                native = runtime.env.get_state()
                xml = native.get("model") or runtime.env.env.sim.model.get_xml()
                if isinstance(xml,bytes): xml=xml.decode()
                image = runtime.reset(xml, raw, seed=seed)
                state = runtime.state()
                assert np.max(np.abs(state-raw)) <= 1e-12
                before = internals(runtime)
                repeat = runtime.reset(xml, state, seed=seed)
                assert np.array_equal(runtime.state(),state) and np.array_equal(image,repeat)
                assert internals(runtime) == before and not runtime.success()
                sh, ih = digest(state), digest(image)
                assert sh not in seen and ih not in old_image_hashes, "Duplicate initialization: stop, do not replace"
                seen.add(sh); old_image_hashes.add(ih)
                np.save(initial/f"{i:03d}.npy",state)
                (initial/f"{i:03d}.xml").write_text(xml)
                row = dict(index=i, environment_seed=seed, flow_seed=c["flow_seed_base"]+i,
                    horizon=400, state_sha256=sh, xml_sha256=hashlib.sha256(xml.encode()).hexdigest(),
                    rgb_sha256=ih, **before)
                records.append(row)
                status("preparing", prepared=len(records), total=c["initializations"])
            finally:
                runtime.close(); runtime=None
        write_new(out/"initializations.json", dict(records=records, policy_inference_calls=0,
            distribution="Pinned native factory draws; exported/restored XML/state; not curated demonstration distribution"))
        # A zero residual must reproduce native source encoding exactly.
        pixels=torch.zeros((1,3,202,202),device="cuda")
        with torch.no_grad():
            assert torch.equal(frozen.native.encoder(pixels), frozen.native.encoder.source(pixels))
        write_new(out/"preflight.json",dict(passed=True,source_encoder_exact=True,
            frozen_zero_residual_exact=True, all_initializations_repeatable=True))
        models={"frozen":frozen,"candidate":candidate}
        runtime=SquareRuntime(metadata, seed=c["constructor_seed_base"])
        outcomes=[]
        class Demo:
            def __init__(self,state,xml): self.states=state[None]; self.attrs={"model_file":xml}
            def __getitem__(self,key):
                assert key=="states"
                return self.states
        for i,row in enumerate(records):
            state=np.load(initial/f"{i:03d}.npy")
            xml=(initial/f"{i:03d}.xml").read_text()
            pair={}
            # Alternate execution order; both arms use the same initial state and per-case noise.
            order=("frozen","candidate") if i%2==0 else ("candidate","frozen")
            for arm in order:
                status("evaluating", completed_pairs=i, current_arm=arm, total=c["initializations"])
                image=runtime.reset(xml,state,seed=row["environment_seed"])
                assert digest(runtime.state())==row["state_sha256"]
                assert digest(image)==row["rgb_sha256"] and internals(runtime)=={k:row[k] for k in ("controller","hidden")}
                directory=out/"evaluations"/f"{i:03d}_{arm}"
                result=evaluate_case(models[arm],cfg,runtime,Demo(state,xml),row,directory,
                    history=False,write_receipt=write_new)
                with np.load(directory/"trace.npz") as trace:
                    assert digest(trace["states"][0])==row["state_sha256"]
                    assert len(trace["actions"])==result["steps"]
                    assert np.isfinite(trace["actions"]).all()
                result.update(arm=arm,trace_sha256=file_sha256(directory/"trace.npz"),
                    video_sha256=file_sha256(directory/"video.mp4"))
                pair[arm]=result
                write_new(directory/"verified.json",result)
            outcomes.append(dict(index=i,**pair))
            atomic_json(out/"records.json",outcomes)
            print(json.dumps(dict(completed_pairs=len(outcomes),total=c["initializations"])),flush=True)
        write_new(out/"completion.json",dict(status="complete",pairs=len(outcomes),
            contract_sha256=file_sha256(args.contract),records_sha256=file_sha256(out/"records.json"),
            initializations_sha256=file_sha256(out/"initializations.json"),
            seconds=time.monotonic()-start,paid_jobs=0,policy_training_updates=0))
        status("complete",completed_pairs=len(outcomes))
    except BaseException as exc:
        atomic_json(out/"failure.json",dict(error=f"{type(exc).__name__}: {exc}",status="incomplete"))
        raise
    finally:
        if runtime is not None: runtime.close()

if __name__=="__main__": main()
