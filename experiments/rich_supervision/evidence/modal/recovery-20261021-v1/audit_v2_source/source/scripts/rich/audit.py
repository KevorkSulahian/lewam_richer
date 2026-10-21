"""Audit pinned source, runtime, data, and optional Tool Hang integration."""

from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lewam.rich_supervision.audit import collect_audit, write_audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=ROOT / "experiments/rich_supervision/protocol.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments/rich_supervision/evidence/phase0")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--runtime-python", default=sys.executable)
    parser.add_argument("--cuda-probe-python", help="Optional separate installed Torch environment; diagnostic only")
    parser.add_argument("--probe-network", action="store_true", help="Fetch public Hub metadata only")
    parser.add_argument("--probe-simulator", action="store_true", help="Run Tool Hang reset/render/step integration check")
    args = parser.parse_args(argv)
    report = collect_audit(args.repo_root, args.config, dataset=args.dataset,
        runtime_python=args.runtime_python, cuda_probe_python=args.cuda_probe_python,
        probe_network=args.probe_network, probe_simulator=args.probe_simulator)
    write_audit(args.output_dir, report)
    print(json.dumps({"status": report["status"], "gate_G0_passed": report["gate_G0_passed"],
                      "receipt": str(args.output_dir / "run_manifest.json"), "blockers": report["blockers"]}))
    return 0 if report["gate_G0_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
