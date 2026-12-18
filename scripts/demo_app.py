"""Deprecated wrapper: use `veritas demo ...` (CLI) or `veritas app` (web UI)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from veritas.cli import build_parser, cmd_demo  # noqa: E402


def main() -> int:
    argv = sys.argv[1:]
    if "--ui" in argv:
        print("Use `veritas app` (or `streamlit run src/veritas/app.py`) instead of --ui.")
        return 2
    parser = build_parser()
    args = parser.parse_args(["demo", *argv])
    return cmd_demo(args)


if __name__ == "__main__":
    raise SystemExit(main())
