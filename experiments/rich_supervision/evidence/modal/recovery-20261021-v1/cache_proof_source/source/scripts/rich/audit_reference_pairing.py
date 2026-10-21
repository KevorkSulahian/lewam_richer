"""Reconstruct all P draws with the unchanged sampler; audit remote configs."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    import modal
    volume=modal.Volume.from_name("lewam-rich-supervision-storage")
    exp=ROOT/"experiments/rich_supervision"
    inventory_path=exp/"evidence/modal/bootstrap-20261018-v2/prepare/dataset_inspection.json"
    inventory=json.loads(inventory_path.read_text())
    episodes=sorted(inventory["episodes"],key=lambda r:r["offset"])
    ep_ids=np.concatenate([np.full(r["length"],r["ep_idx"],dtype=np.int32) for r in episodes])
    steps=np.concatenate([np.arange(r["length"],dtype=np.int32) for r in episodes])
    class Metadata:
        column_names=["ep_idx","step_idx"]
        def get_col_data(self,key):return {"ep_idx":ep_ids,"step_idx":steps}[key]
        def get_row_data(self,indices):return {"ep_idx":ep_ids[indices],"step_idx":steps[indices]}
    # Execute just the protected native sampler, with no simulator/Torch import.
    sampler_path=ROOT/"lewam/eval/episodes.py"
    node=next(n for n in ast.parse(sampler_path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="sample_eval_episodes")
    module=ast.parse("from __future__ import annotations\n");module.body.append(node)
    namespace={"np":np,"episode_col":lambda dataset:"ep_idx"}
    exec(compile(module,str(sampler_path),"exec"),namespace)
    selections={}
    lengths={r["ep_idx"]:r["length"] for r in episodes}
    for seed in (42,0,1):
        selected,starts,offsets=namespace["sample_eval_episodes"](Metadata(),50,seed,80,full_traj=True)
        expected=np.sort(np.random.default_rng(seed).choice(len(episodes),50,replace=False))
        assert selected==[episodes[int(i)]["ep_idx"] for i in expected]
        assert starts==[0]*50 and offsets==[lengths[i]-1 for i in selected]
        selections[str(seed)]={"episodes":selected,"starts":starts,"goal_offsets":offsets,"budgets":[2*i for i in offsets]}
    previous=json.loads((exp/"evidence/modal/authors-tc-seed42-20261019-v2/author_eval/episode_selection.json").read_text())
    for key in ("episodes","starts","goal_offsets","budgets"):assert previous[key]==selections["42"][key]
    roots=["p_tc_seed42-20261019-v1","authors_tc_authors-tc-seed42-20261019-v2"]
    roots+=[f"{model}_p_seed{seed}_p-three-seeds-20261019-v1" for model in ("authors","ours") for seed in (0,1)]
    hashes={}
    for name in roots:
        payload=b"".join(volume.read_file(f"/checkpoints/{name}/lewam_config.json"))
        hashes[name]=hashlib.sha256(payload).hexdigest()
        config=json.loads(payload)
        assert config["goal_type"]=="none" and config["history_len"]==2
    assert len(set(hashes.values()))==1,"Review changed normalization or architecture before claiming matching"
    receipt={"status":"passed","synthetic":False,"checked_at":utc_now(),"scope":"post-run audit, no policy inference or training repeated",
        "source_inventory_sha256":file_sha256(inventory_path),"native_sampler_sha256":file_sha256(sampler_path),
        "method":"Protected native sampler executed on independently reconstructed source episode/step metadata; seed 42 also matches the earlier actual-dataset sampler receipt",
        "same_configuration_bytes_including_normalization":True,"checkpoint_config_sha256":hashes,
        "selections":selections,"note":"Seeds may share episodes; the two models within each seed use the same deterministic native draw"}
    target=exp/"evidence/modal/p-three-seeds-20261019-v1/pairing_audit.json"
    atomic_json(target,receipt)
    print(json.dumps({"status":"passed","draws":len(selections),"remote_configs":len(hashes),"same_config_sha256":next(iter(hashes.values()))},indent=2))


if __name__=="__main__":main()
