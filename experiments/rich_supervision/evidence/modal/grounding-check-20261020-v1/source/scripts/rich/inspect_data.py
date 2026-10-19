"""Inspect immutable benchmark inputs without importing Torch or a simulator."""

from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lewam.rich_supervision.inspection import inspect_hdf5
from lewam.rich_supervision.provenance import atomic_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON receipt, also written on validation failures")
    parser.add_argument("--views", nargs="+", default=["pixels"])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--skip-file-hash", action="store_true", help="Diagnostic only; cannot establish immutable provenance")
    parser.add_argument("--synthetic", action="store_true", help="Required for generated fixture data; never a benchmark result")
    args = parser.parse_args(argv)
    if args.output.resolve() == args.dataset.resolve():
        parser.error("Receipt output must not overwrite the dataset")
    report = inspect_hdf5(args.dataset, views=tuple(args.views), image_size=args.image_size,
                          action_dim=args.action_dim, synthetic=args.synthetic,
                          expected_sha256=args.expected_sha256, hash_file=not args.skip_file_hash)
    atomic_json(args.output, report)
    print(json.dumps({"status": report["status"], "synthetic": report["synthetic"],
                      "receipt": str(args.output), "errors": report["errors"]}))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
