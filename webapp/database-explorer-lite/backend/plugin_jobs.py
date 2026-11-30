"""Persistent, cancellable background execution for external Plug-in tools.

Stage 2 deliberately uses the same on-disk job/status model as Analysis Tools,
while keeping the existing synchronous /tools/{id}/run endpoint unchanged.
Plugin code runs in a child process, not the FastAPI worker.  One local process
queue is supported (run Uvicorn with a single worker).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, HTTPException

from analysis_results import AnalysisResultError, get_analysis_result_store
from tool_runtime import discover_tools

router = APIRouter(tags=["Plug-in jobs"])

VALID_JOB_ID = re.compile(r"^[0-9a-f]{32}$")
MAX_PAYLOAD_BYTES = 96 * 1024 * 1024
MAX_PENDING_JOBS = 32
MAX_LOG_TAIL = 5000
TERMINAL_STATUSES = {"completed", "failed", "cancelled", "interrupted"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: Path, data: Any) -> None:
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("x", encoding="utf-8") as file:
            os.chmod(temp, 0o600)
            json.dump(data, file, ensure_ascii=False, allow_nan=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _tool_spec(tool_id: str):
    specs, _ = discover_tools()
    spec = next((item for item in specs if item.id == tool_id), None)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"Plug-in tool not found: {tool_id}")
    return spec


class PluginJobManager:
    """One queue and one subprocess at a time, with on-disk status and results.

    Jobs survive page refreshes. Queued jobs are recovered after server restart;
    running jobs are marked interrupted since their previous subprocess cannot
    be safely reattached to a new web-server process.
    """

    def __init__(self, root: Path):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lock = threading.RLock()
        self.condition = threading.Condition(self.lock)
        self.pending: deque[str] = deque()
        self.active: dict[str, subprocess.Popen] = {}
        self.worker: threading.Thread | None = None
        self._recover()

    def _path(self, job_id: str) -> Path:
        if not VALID_JOB_ID.fullmatch(job_id):
            raise HTTPException(status_code=400, detail="Invalid plugin job ID")
        return self.root / job_id

    def _read_status(self, job_id: str) -> dict[str, Any]:
        path = self._path(job_id) / "status.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Plugin job not found") from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=500, detail=f"Could not read plugin job status: {exc}") from exc
        if not isinstance(data, dict) or data.get("jobId") != job_id:
            raise HTTPException(status_code=500, detail="Invalid plugin job status file")
        return data

    def _write_status(self, job_id: str, **fields: Any) -> dict[str, Any]:
        # Caller holds the lock; update from latest file to avoid lost transitions.
        try:
            state = self._read_status(job_id)
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
            state = {"jobId": job_id}
        state.update(fields)
        state["updatedAt"] = _now()
        _write_json_atomic(self._path(job_id) / "status.json", state)
        return state

    def _recover(self) -> None:
        with self.lock:
            for entry in sorted(self.root.glob("*/status.json")):
                job_id = entry.parent.name
                if not VALID_JOB_ID.fullmatch(job_id):
                    continue
                try:
                    state = self._read_status(job_id)
                except HTTPException:
                    continue
                if state.get("status") == "running":
                    self._write_status(
                        job_id, status="interrupted", finishedAt=_now(),
                        error="Backend restarted while this plug-in job was running. Submit it again.",
                    )
                    (entry.parent / "payload.json").unlink(missing_ok=True)
                elif state.get("status") == "queued":
                    if (entry.parent / "payload.json").is_file():
                        self.pending.append(job_id)
                    else:
                        self._write_status(
                            job_id, status="failed", finishedAt=_now(),
                            error="Queued plug-in job has no input payload.",
                        )
            if self.pending:
                self._start_worker()

    def _start_worker(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        self.worker = threading.Thread(target=self._worker_loop, name="plugin-job-worker", daemon=True)
        self.worker.start()

    def submit(self, tool_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        spec = _tool_spec(tool_id)
        if not isinstance(payload, dict) or not isinstance(payload.get("dataset"), dict):
            raise HTTPException(status_code=422, detail="Expected an object containing dataset and params")
        if not isinstance(payload.get("params", {}), dict):
            raise HTTPException(status_code=422, detail="params must be an object")
        try:
            encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=f"Plugin payload must be valid JSON: {exc}") from exc
        if len(encoded) > MAX_PAYLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Plug-in input exceeds the per-job limit (96 MiB)")

        with self.condition:
            if len(self.pending) >= MAX_PENDING_JOBS:
                raise HTTPException(status_code=429, detail="Plug-in job queue is full")
            job_id = uuid.uuid4().hex
            folder = self._path(job_id)
            folder.mkdir(mode=0o700)
            try:
                _write_json_atomic(folder / "payload.json", payload)
                self._write_status(
                    job_id, status="queued", createdAt=_now(), toolId=tool_id,
                    toolName=spec.name, rowCount=len(payload["dataset"].get("ids", [])),
                )
            except Exception:
                (folder / "payload.json").unlink(missing_ok=True)
                (folder / "status.json").unlink(missing_ok=True)
                folder.rmdir()
                raise
            self.pending.append(job_id)
            self._start_worker()
            self.condition.notify_all()
            return self.get(job_id)

    def get(self, job_id: str) -> dict[str, Any]:
        with self.lock:
            state = dict(self._read_status(job_id))
            state["hasResult"] = state.get("status") == "completed" and (self._path(job_id) / "result.json").is_file()
            if job_id in self.pending:
                state["queuePosition"] = list(self.pending).index(job_id) + 1
            log_file = self._path(job_id) / "worker.log"
            if log_file.exists():
                with log_file.open("rb") as file:
                    file.seek(0, os.SEEK_END)
                    size = file.tell()
                    file.seek(max(0, size - MAX_LOG_TAIL))
                    state["logTail"] = file.read().decode("utf-8", errors="replace")
            return state

    def list_active(self) -> list[dict[str, Any]]:
        """Return only queued/running jobs; ignore corrupt or partial status files."""
        with self.lock:
            jobs: list[dict[str, Any]] = []
            for path in self.root.glob("*/status.json"):
                job_id = path.parent.name
                if not VALID_JOB_ID.fullmatch(job_id):
                    continue
                try:
                    status = self._read_status(job_id)
                except HTTPException:
                    continue
                if status.get("status") in {"queued", "running"}:
                    jobs.append({
                        "jobId": job_id,
                        "status": status["status"],
                        "toolName": status.get("toolName") or status.get("toolId") or "Plug-in tool",
                        "createdAt": status.get("createdAt"),
                    })
            return sorted(jobs, key=lambda item: item.get("createdAt") or "")

    def result(self, job_id: str) -> dict[str, Any]:
        with self.lock:
            state = self._read_status(job_id)
            if state.get("status") != "completed":
                raise HTTPException(status_code=409, detail="Plug-in job has not completed successfully")
            try:
                result = json.loads((self._path(job_id) / "result.json").read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise HTTPException(status_code=500, detail=f"Cannot read plug-in result: {exc}") from exc
            if not isinstance(result, dict):
                raise HTTPException(status_code=500, detail="Invalid plug-in result")
            return result

    @staticmethod
    def _stop_process(proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
            proc.wait(timeout=4)
        except (ProcessLookupError, OSError, subprocess.TimeoutExpired):
            if proc.poll() is None:
                try:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                except ProcessLookupError:
                    pass
                proc.wait(timeout=4)

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self.condition:
            state = self._read_status(job_id)
            if state.get("status") in TERMINAL_STATUSES:
                return self.get(job_id)
            self._write_status(job_id, status="cancelled", finishedAt=_now())
            if job_id in self.pending:
                self.pending.remove(job_id)
            proc = self.active.get(job_id)
            self.condition.notify_all()
        if proc is not None:
            self._stop_process(proc)
        (self._path(job_id) / "payload.json").unlink(missing_ok=True)
        return self.get(job_id)

    def _worker_loop(self) -> None:
        while True:
            with self.condition:
                while not self.pending:
                    self.condition.wait()
                job_id = self.pending.popleft()
                if self._read_status(job_id).get("status") != "queued":
                    continue
                self._write_status(job_id, status="running", startedAt=_now())
            self._execute(job_id)

    def _persist_analyses(self, job_id: str, result: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        analyses = result.pop("addAnalysis", [])
        if not analyses:
            return result, []
        input_payload = json.loads((self._path(job_id) / "payload.json").read_text(encoding="utf-8"))
        dataset = input_payload["dataset"]
        ids = [str(row_id) for row_id in dataset.get("ids", [])]
        fingerprint = hashlib.sha256(
            json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        state = self._read_status(job_id)
        stored: list[str] = []
        try:
            for analysis in analyses:
                prepared = dict(analysis)
                src = dict(prepared.get("source") or {})
                src.update({"rowCount": len(ids), "datasetFingerprint": fingerprint})
                dataset_id = dataset.get("meta", {}).get("datasetId") if isinstance(dataset.get("meta"), dict) else None
                if dataset_id is not None:
                    src["datasetId"] = str(dataset_id)
                prepared["source"] = src
                prepared["producer"] = {"kind": "plugin", "id": state["toolId"], "jobId": job_id}
                record = get_analysis_result_store().create(prepared)
                stored.append(record["id"])
            result["analysisResultIds"] = stored
            return result, stored
        except Exception:
            store = get_analysis_result_store()
            for stored_id in stored:
                store.delete(stored_id)
            raise

    def _execute(self, job_id: str) -> None:
        folder = self._path(job_id)
        command = [sys.executable, "-u", str(Path(__file__).with_name("plugin_job_worker.py")),
                   job_id, str(folder / "payload.json"), str(folder / "raw_result.json")]
        try:
            with (folder / "worker.log").open("ab") as log:
                proc = subprocess.Popen(
                    command, cwd=Path(__file__).parent, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=(os.name == "posix"),
                )
                with self.lock:
                    self.active[job_id] = proc
                    cancelled = self._read_status(job_id).get("status") == "cancelled"
                if cancelled:
                    self._stop_process(proc)
                return_code = proc.wait()
            with self.lock:
                self.active.pop(job_id, None)
                if self._read_status(job_id).get("status") == "cancelled":
                    return
                if return_code != 0:
                    self._write_status(job_id, status="failed", finishedAt=_now(),
                                       error=f"Plug-in worker exited with code {return_code}. See worker log.")
                    return
                raw = json.loads((folder / "raw_result.json").read_text(encoding="utf-8"))
                normalized, ids = self._persist_analyses(job_id, raw)
                if self._read_status(job_id).get("status") == "cancelled":
                    for stored_id in ids:
                        get_analysis_result_store().delete(stored_id)
                    return
                _write_json_atomic(folder / "result.json", normalized)
                self._write_status(job_id, status="completed", finishedAt=_now(),
                                   message=normalized.get("message", "Plug-in completed."),
                                   analysisResultIds=ids)
        except Exception as exc:
            with self.lock:
                self.active.pop(job_id, None)
                if self._read_status(job_id).get("status") != "cancelled":
                    self._write_status(job_id, status="failed", finishedAt=_now(), error=str(exc))
        finally:
            (folder / "payload.json").unlink(missing_ok=True)
            (folder / "raw_result.json").unlink(missing_ok=True)


_managers: dict[str, PluginJobManager] = {}
_managers_lock = threading.Lock()


def get_plugin_job_manager() -> PluginJobManager:
    # Determine on request so main.py can populate environment from .env first.
    default_root = Path(__file__).resolve().parents[3] / "plugin_jobs"
    root = Path(os.environ.get("MOLCRAFT_PLUGIN_JOBS_DIR", str(default_root))).expanduser().resolve()
    with _managers_lock:
        key = str(root)
        if key not in _managers:
            _managers[key] = PluginJobManager(root)
        return _managers[key]


@router.post("/tools/{tool_id}/jobs", status_code=202)
def create_plugin_job(tool_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    return get_plugin_job_manager().submit(tool_id, payload)


@router.get("/tools/jobs/active")
def list_active_plugin_jobs() -> dict[str, Any]:
    return {"jobs": get_plugin_job_manager().list_active()}


@router.get("/tools/jobs/{job_id}")
def get_plugin_job(job_id: str) -> dict[str, Any]:
    return get_plugin_job_manager().get(job_id)


@router.get("/tools/jobs/{job_id}/result")
def get_plugin_job_result(job_id: str) -> dict[str, Any]:
    return get_plugin_job_manager().result(job_id)


@router.delete("/tools/jobs/{job_id}")
def cancel_plugin_job(job_id: str) -> dict[str, Any]:
    return get_plugin_job_manager().cancel(job_id)
