"""Deprecated wrapper: use `veritas download-data ...` instead."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from veritas.cli import cmd_download_data, build_parser  # noqa: E402


def main() -> int:
    parser = build_parser()
    args = parser.parse_args(["download-data", *sys.argv[1:]])
    args.config = getattr(args, "config", "configs/default.yaml")
    return cmd_download_data(args)


if __name__ == "__main__":
    raise SystemExit(main())
