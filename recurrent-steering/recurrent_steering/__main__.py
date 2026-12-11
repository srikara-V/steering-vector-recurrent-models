"""Run the pinned Huginn steering study."""

import argparse
from pathlib import Path

from .model import load_model
from .smoke import smoke


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cuda:0 or mps")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("smoke")
    check.add_argument("--max-tokens", type=int, default=3)
    check.add_argument("--output", type=Path, default=Path("results/smoke.json"))
    for name in ("extract", "evaluate", "plot"):
        sub = commands.add_parser(name)
        sub.add_argument("config", type=Path)
        if name in ("evaluate", "plot"):
            sub.add_argument("--shards", type=int, default=1)
        if name == "evaluate":
            sub.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if args.command == "smoke":
        smoke(*load_model(args.device, args.dtype), args.output, args.max_tokens)
    elif args.command == "plot":
        from .plots import plot
        plot(args.config, args.shards)
    elif args.command == "extract":
        from .experiment import extract
        extract(*load_model(args.device, args.dtype), args.config)
    else:
        from .experiment import evaluate
        if not 0 <= args.shard_index < args.shards:
            parser.error("shard-index must be in [0, shards)")
        evaluate(*load_model(args.device, args.dtype), args.config, args.shards, args.shard_index)


if __name__ == "__main__":
    main()
