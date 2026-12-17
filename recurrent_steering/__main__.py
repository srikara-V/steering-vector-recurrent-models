"""Sanity checks for the pinned Huginn checkpoint and the boundary intervention."""

import argparse
from pathlib import Path

from .model import load_model
from .smoke import smoke


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cuda:0 or mps")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("smoke", help="Generate at several depths and check injections")
    check.add_argument("--max-tokens", type=int, default=3)
    check.add_argument("--output", type=Path, default=Path("results/smoke.json"))
    args = parser.parse_args()
    if args.command == "smoke":
        smoke(*load_model(args.device, args.dtype), args.output, args.max_tokens)


if __name__ == "__main__":
    main()
