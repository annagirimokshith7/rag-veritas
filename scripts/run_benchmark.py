"""Deprecated wrapper: use `veritas benchmark ...` instead."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from veritas.cli import build_parser, cmd_benchmark  # noqa: E402


def main() -> int:
    parser = build_parser()
    args = parser.parse_args(["benchmark", *sys.argv[1:]])
    return cmd_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
