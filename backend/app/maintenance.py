"""Maintenance commands. Run from backend/:

    python -m app.maintenance reconcile [--grace-seconds 600]

`reconcile` repairs leftovers from partial failures across PostgreSQL, Qdrant and
the upload directory (see RagPipeline.reconcile). Safe to run at any time.
"""

import argparse
import json

from app.core.logging import setup_logging
from app.rag.pipeline import RagPipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.maintenance")
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("reconcile", help="remove orphaned chunks/files, finish stuck deletions")
    rec.add_argument("--grace-seconds", type=float, default=600, help="ignore anything younger than this (default 600)")
    args = parser.parse_args()

    setup_logging()
    if args.command == "reconcile":
        print(json.dumps(RagPipeline().reconcile(args.grace_seconds), indent=2))


if __name__ == "__main__":
    main()
