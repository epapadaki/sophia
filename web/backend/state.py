"""Application state and background jobs.

kdash is a single-user local tool (like GeneCurator): the server keeps ONE ``kdash.session.Session``,
which owns all analysis state and logs every action. The only other server-side state is the background
jobs that report progress to the browser.
"""
from __future__ import annotations

import math
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from kdash.session import Session


@dataclass
class Job:
    id: str
    kind: str
    status: str = "running"          # running | done | error
    progress: float = 0.0
    message: str = ""
    result: Any = None
    error: str | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None

    def view(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "status": self.status, "progress": round(self.progress, 4),
                "message": self.message, "result": clean(self.result), "error": self.error,
                "seconds": round((self.finished or time.time()) - self.started, 1)}


class AppState:
    def __init__(self) -> None:
        self.session = Session()
        self.replay_report: dict | None = None
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()      # one state-changing job at a time

    def busy(self) -> Job | None:
        return next((j for j in self.jobs.values() if j.status == "running"), None)

    def start(self, kind: str, fn: Callable[[Job], Any]) -> Job:
        """Run ``fn(job)`` in a background thread; fn may update job.progress / job.message."""
        running = self.busy()
        if running is not None:
            raise RuntimeError(f"another task is running ({running.kind}); wait for it to finish")
        job = Job(uuid.uuid4().hex[:10], kind)
        self.jobs[job.id] = job

        def target():
            with self.lock:
                try:
                    job.result = fn(job)
                    job.status, job.progress = "done", 1.0
                except Exception as e:
                    job.status, job.error = "error", f"{type(e).__name__}: {e}"
                    job.message = traceback.format_exc(limit=3)
                finally:
                    job.finished = time.time()

        threading.Thread(target=target, daemon=True).start()
        return job


STATE = AppState()


# ---------------------------------------------------------------------- JSON cleaning
def clean(x: Any) -> Any:
    """Make anything JSON-safe: numpy -> python, NaN/inf -> None, DataFrame -> records."""
    if x is None or isinstance(x, (str, bool)):
        return x
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, pd.DataFrame):
        return [clean(r) for r in x.to_dict("records")]
    if isinstance(x, pd.Series):
        return clean(x.tolist())
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [clean(v) for v in x]
    if hasattr(x, "model_dump"):
        return clean(x.model_dump())
    return str(x)
