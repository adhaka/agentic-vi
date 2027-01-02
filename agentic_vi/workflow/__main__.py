"""Command line entry point for trusted model code."""

import argparse
import json
from importlib import import_module
from pathlib import Path

from . import Config, Gates, checkpoint_cost, run, stan_target, torch_target


def resolve(spec):
    module, sep, attr = spec.partition(":")
    if not sep or not module or not attr:
        raise ValueError("Expected an importable module:callable")
    fn = getattr(import_module(module), attr)
    if not callable(fn):
        raise TypeError(f"{spec} must be callable")
    return fn


def main():
    parser = argparse.ArgumentParser(
        description="Diagnose four VI starts and run bounded follow-ups"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--torch", metavar="MODULE:FUNCTION", help="trusted unconstrained log joint")
    group.add_argument("--stan", type=Path, help="trusted .stan or BridgeStan shared library")
    parser.add_argument("--dim", type=int, help="number of unconstrained Torch parameters")
    parser.add_argument(
        "--single", action="store_true", help="vectorize a single-point Torch joint"
    )
    parser.add_argument("--data", type=Path, help="Stan data JSON")
    parser.add_argument("--name", help="target identifier including data version")
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-actions", type=int, default=2)
    parser.add_argument("--budget", type=int, required=True, help="total target-evaluation units")
    parser.add_argument("--gates", type=Path, help="JSON overrides of exploratory tolerances")
    parser.add_argument(
        "--policy", metavar="MODULE:FUNCTION", help="optional trusted decision callback"
    )
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    if args.torch and (not args.dim or args.data):
        parser.error("--torch requires --dim and takes data through the callable")
    if args.stan and (args.dim is not None or args.single):
        parser.error("--dim and --single apply only to Torch")
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    config = Config(args.steps, batch=args.batch, lr=args.lr)
    gates = Gates(**json.loads(args.gates.read_text())) if args.gates else Gates()
    if args.stan:
        model = stan_target(args.stan, args.data, name=args.name)
    else:
        model = torch_target(
            resolve(args.torch), args.dim, name=args.name or args.torch, batched=not args.single
        )
    print("Initial checkpoint cost", checkpoint_cost(model, config))
    result = run(
        model,
        config=config,
        gates=gates,
        output=args.output,
        seed=args.seed,
        max_actions=args.max_actions,
        budget=args.budget,
        policy=resolve(args.policy) if args.policy else None,
    )
    print(result["outcome"], result["stop_reason"])
    print("Report", args.output / "report.md")


if __name__ == "__main__":
    main()
