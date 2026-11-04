"""Command-line entry points for inspection and guarded checkpoint editing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .checkpoints import apply_proposal, inspect_checkpoint
from .proposals import EditBudget, load_proposal


def main() -> None:
    parser = argparse.ArgumentParser(prog="weight-space-repair")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="strictly inspect a LeWAM checkpoint")
    inspect.add_argument("--checkpoint", type=Path, required=True)
    inspect.add_argument("--config", type=Path, required=True)
    inspect.add_argument("--output", type=Path, required=True)

    apply = commands.add_parser("apply", help="apply a bounded JSON proposal to a copied checkpoint")
    apply.add_argument("--checkpoint", type=Path, required=True)
    apply.add_argument("--config", type=Path, required=True)
    apply.add_argument("--proposal", type=Path, required=True)
    apply.add_argument("--output", type=Path, required=True)
    apply.add_argument("--max-changed-parameters", type=int, default=256)
    apply.add_argument("--max-fraction", type=float, default=0.0001)
    apply.add_argument("--max-abs-delta", type=float, default=0.01)
    apply.add_argument("--max-l2-delta", type=float, default=0.5)
    apply.add_argument("--allow-negative-control", action="store_true")
    args = parser.parse_args()

    if args.command == "inspect":
        result = inspect_checkpoint(args.checkpoint, args.config)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return

    proposal = load_proposal(args.proposal, allow_negative_control=args.allow_negative_control)
    budget = EditBudget(
        max_changed_parameters=args.max_changed_parameters,
        max_fraction=args.max_fraction,
        max_abs_delta=args.max_abs_delta,
        max_l2_delta=args.max_l2_delta,
    )
    print(json.dumps(apply_proposal(
        args.checkpoint, args.config, proposal, args.output, budget=budget,
        allow_negative_control=args.allow_negative_control,
    ), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
