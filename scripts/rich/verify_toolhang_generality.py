"""Independently audit saved Tool Hang qualification artifacts without policy actions."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.provenance import atomic_json, file_sha256, utc_now
from lewam.rich_supervision.toolhang_generality import source_gate, validate_source_trace
from scripts.rich.run_toolhang_generality import make_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    contract = json.loads(args.contract.read_text())
    summary = json.loads((args.run / "summary.json").read_text())
    assert summary["contract_sha256"] == file_sha256(args.contract)
    assert summary["source_sha256"] == file_sha256(ROOT / "scripts/rich/run_toolhang_generality.py")
    records = summary["records"]
    assert records == json.loads((args.run / "source_attempts.json").read_text())
    expected = source_gate(records, contract["initializations"])
    assert expected == summary["gate"]
    env = make_env(contract["constructor_seed_base"])
    checks = []
    try:
        for record in records:
            path = args.run / "sources" / f"{record['label']}.npz"
            video = args.run / "sources" / f"{record['label']}.mp4"
            assert file_sha256(path) == record["trace_sha256"]
            assert file_sha256(video) == record["video_sha256"]
            with np.load(path) as data:
                trace = {key: data[key] for key in data.files}
            persistent = validate_source_trace(trace)
            env.set_state(trace["post_final_state"])
            task = env.env.env
            terminal_native = bool(task._check_success())
            eef = task.sim.data.site_xpos[env._eef_site]
            separation = min(float(np.linalg.norm(eef - task.sim.data.body_xpos[task.obj_body_id[key]]))
                             for key in ("frame", "tool"))
            gripper_open = bool(trace["actions"][-1, 6] < 0)
            reconstructed = persistent and terminal_native and separation > .08 and gripper_open
            assert reconstructed == record["native_success"]
            checks.append(dict(label=record["label"], trace_hash=True, video_hash=True,
                               terminal_native=terminal_native, eef_object_separation_m=separation,
                               gripper_open=gripper_open, qualified=reconstructed))
    finally:
        env.close()
    receipt = dict(status="passed", created_at=utc_now(), attempts=len(checks),
                   all_hashes_and_terminal_outcomes_verified=True, checks=checks,
                   gate=expected, simulator_actions=0, policy_calls=0, optimizer_updates=0)
    atomic_json(args.run / "independent_verification.json", receipt)
    print(json.dumps(dict(status="passed", attempts=len(checks), gate=expected)), flush=True)


if __name__ == "__main__":
    main()
