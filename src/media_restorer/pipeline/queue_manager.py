"""Persistent batch job queue with atomic state saving and crash recovery."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from media_restorer.config import AppConfig
from media_restorer.data.dataset import IMAGE_EXTENSIONS
from media_restorer.pipeline.image_pipeline import process_image_or_folder
from media_restorer.pipeline.video_pipeline import VIDEO_EXTENSIONS, process_video


@dataclass
class QueueJob:
    job_id: str
    input_path: str
    output_path: str
    media_type: str        # "image" | "video"
    status: str = "pending"  # "pending" | "running" | "completed" | "failed"
    error: str = ""
    updated_at: float = 0.0


class BatchQueueManager:
    """Drop folders or files into a JSON-backed queue that safely resumes after crashes/reboots."""

    def __init__(self, queue_file: str | Path = "outputs/clearview_queue.json") -> None:
        self.queue_file = Path(queue_file)
        self.queue_file.parent.mkdir(parents=True, exist_ok=True)
        self.jobs: list[QueueJob] = self._load()

    def _load(self) -> list[QueueJob]:
        if not self.queue_file.is_file():
            return []
        raw = json.loads(self.queue_file.read_text(encoding="utf-8"))
        return [QueueJob(**item) for item in raw]

    def _save(self) -> None:
        tmp = self.queue_file.with_suffix(".tmp.json")
        tmp.write_text(json.dumps([asdict(j) for j in self.jobs], indent=2), encoding="utf-8")
        os.replace(tmp, self.queue_file)

    def add_path(self, input_path: str | Path, output_dir: str | Path) -> int:
        """Enqueue a single file or recursively enqueue all images & videos in a directory."""
        inp = Path(input_path).resolve()
        out_dir = Path(output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        targets = sorted(p for p in inp.rglob("*") if p.is_file()) if inp.is_dir() else [inp]
        existing_inputs = {j.input_path for j in self.jobs if j.status in ("pending", "running")}
        added = 0

        for path in targets:
            ext = path.suffix.lower()
            if ext in IMAGE_EXTENSIONS:
                mtype = "image"
                out_file = out_dir / f"{path.stem}_restored.png"
            elif ext in VIDEO_EXTENSIONS:
                mtype = "video"
                out_file = out_dir / f"{path.stem}_restored.mp4"
            else:
                continue

            if str(path) in existing_inputs:
                continue

            job_id = f"job_{int(time.time() * 1000)}_{added}"
            self.jobs.append(
                QueueJob(
                    job_id=job_id,
                    input_path=str(path),
                    output_path=str(out_file),
                    media_type=mtype,
                    status="pending",
                    updated_at=time.time(),
                )
            )
            added += 1

        self._save()
        return added

    def reset_failed(self) -> int:
        count = 0
        for job in self.jobs:
            if job.status == "failed":
                job.status = "pending"
                job.error = ""
                job.updated_at = time.time()
                count += 1
        self._save()
        return count

    def run_all(self, cfg: AppConfig) -> None:
        """Execute pending and interrupted ('running') jobs sequentially with crash recovery."""
        for job in self.jobs:
            if job.status not in ("pending", "running"):
                continue

            job.status = "running"
            job.error = ""
            job.updated_at = time.time()
            self._save()

            print(f"\n[Queue] Starting {job.media_type} job {job.job_id}: {job.input_path}")
            try:
                if job.media_type == "video":
                    process_video(job.input_path, job.output_path, cfg)
                else:
                    process_image_or_folder(job.input_path, job.output_path, cfg)
                job.status = "completed"
                job.updated_at = time.time()
            except Exception as exc:
                job.status = "failed"
                job.error = str(exc)
                job.updated_at = time.time()
                print(f"[Queue] Job {job.job_id} FAILED: {exc}")
            finally:
                self._save()
