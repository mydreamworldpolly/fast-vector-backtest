"""Command line interface."""

from __future__ import annotations

import argparse
import json

from .examples.etf_rotation_demo import run_demo as run_etf_demo
from .examples.synthetic_rotation_demo import run_demo as run_synthetic_demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fastbt")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run a synthetic formula screening demo.")
    etf_demo = sub.add_parser("etf-demo", help="Run an ETF-style rotation screening demo with packaged CSV data.")
    etf_demo.add_argument("--output", help="Write strategy and equal-weight NAV curves to this CSV path.")
    sub.add_parser("benchmark", help="Run the small synthetic benchmark.")
    args = parser.parse_args(argv)
    if args.command == "etf-demo":
        summary = run_etf_demo(output=args.output)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command in {"demo", "benchmark"}:
        summary = run_synthetic_demo()
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
