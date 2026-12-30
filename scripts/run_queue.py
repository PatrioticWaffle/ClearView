#!/usr/bin/env python3
"""CLI for managing and running the crash-resilient ClearView batch queue."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from media_restorer.config import default_config_path, load_config
from media_restorer.pipeline.queue_manager import BatchQueueManager


def main() -> None:
    parser = argparse.ArgumentParser(description="ClearView persistent batch queue & crash recovery CLI.")
    parser.add_argument("--queue-file", type=Path, default=Path("outputs/clearview_queue.json"))
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_add = sub.add_parser("add", help="Add a file or folder of images/videos to the queue")
    p_add.add_argument("input", type=Path)
    p_add.add_argument("--output-dir", "-o", type=Path, default=Path("outputs/batch"))

    sub.add_parser("list", help="List all jobs in the queue")
    sub.add_parser("reset-failed", help="Re-queue failed jobs as pending")

    p_run = sub.add_parser("run", help="Run all pending or crash-interrupted jobs")
    p_run.add_argument(
        "--config", "-c", type=Path, default=default_config_path("configs/ryzen_780m_laptop.yaml")
    )

    args = parser.parse_args()
    mgr = BatchQueueManager(args.queue_file)

    if args.cmd == "add":
        n = mgr.add_path(args.input, args.output_dir)
        print(f"Queued {n} new media file(s) in {args.queue_file}")
    elif args.cmd == "list":
        if not mgr.jobs:
            print("Queue is empty.")
        for j in mgr.jobs:
            err = f" | err={j.error}" if j.error else ""
            print(f"[{j.status:9s}] ({j.media_type:5s}) {j.input_path} -> {j.output_path}{err}")
    elif args.cmd == "reset-failed":
        n = mgr.reset_failed()
        print(f"Reset {n} failed job(s) back to pending.")
    elif args.cmd == "run":
        cfg = load_config(args.config if args.config.exists() else None)
        mgr.run_all(cfg)


if __name__ == "__main__":
    main()
