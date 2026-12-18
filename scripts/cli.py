"""Thin wrapper for the installed CLI. See `veritas --help`."""

from veritas.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
