"""Opaque, local file staging for generic asynchronous plug-in file inputs.

Uploaded files are *not* executable code. A tool receives a validated, server-owned
path only after it explicitly declares an input of type ``file``. Files survive
queued jobs and backend restarts; unused files can be removed via DELETE.

AutomaticMolCraft currently targets a trusted single-user/local deployment. Do not
expose file-upload endpoints publicly without authentication and access controls.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

router = APIRouter(tags=["Plug-in file uploads"])
UPLOAD_ID = re.compile(r"^[0-9a-f]{32}$")
MAX_FILE_BYTES = 96 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024


def _root() -> Path:
    default = Path(__file__).resolve().parents[3] / "plugin_uploads"
    root = Path(os.environ.get("MOLCRAFT_PLUGIN_UPLOADS_DIR", str(default))).expanduser().resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def _directory(upload_id: str) -> Path:
    if not isinstance(upload_id, str) or not UPLOAD_ID.fullmatch(upload_id):
        raise ValueError("Invalid plug-in file token")
    return _root() / upload_id


def resolve_uploaded_file(upload_id: str) -> dict:
    """Resolve an opaque upload ID; never accept a client-specified filesystem path."""
    directory = _directory(upload_id)
    try:
        meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Uploaded file not found. Upload the file again.") from exc
    path = directory / "content"
    if not path.is_file() or path.is_symlink():
        raise ValueError("Uploaded file is missing. Upload the file again.")
    return {"path": str(path), "filename": meta["filename"], "size": meta["size"]}


@router.post("/tools/uploads", status_code=201)
async def upload_plugin_file(file: UploadFile = File(...)) -> dict:
    filename = str(file.filename or "").replace("\\", "/").split("/")[-1]
    if not filename or filename in {".", ".."} or len(filename) > 200:
        raise HTTPException(status_code=422, detail="Provide a valid filename (200 characters maximum)")
    upload_id = secrets.token_hex(16)
    directory = _directory(upload_id)
    directory.mkdir(mode=0o700)
    size = 0
    try:
        with (directory / "content").open("xb") as out:
            os.chmod(out.name, 0o600)
            while True:
                chunk = await file.read(CHUNK_SIZE)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_FILE_BYTES:
                    raise HTTPException(status_code=413, detail="Plug-in file exceeds 96 MiB")
                out.write(chunk)
        if not size:
            raise HTTPException(status_code=422, detail="Uploaded file is empty")
        (directory / "metadata.json").write_text(json.dumps({
            "filename": filename, "size": size, "createdAt": datetime.now(timezone.utc).isoformat()
        }), encoding="utf-8")
        return {"uploadId": upload_id, "filename": filename, "size": size}
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    finally:
        await file.close()


@router.get("/tools/uploads/{upload_id}")
def get_plugin_upload(upload_id: str) -> dict:
    """Preflight a saved file used by a later workflow step (no filesystem paths exposed)."""
    try:
        info = resolve_uploaded_file(upload_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"uploadId": upload_id, "filename": info["filename"], "size": info["size"]}


@router.delete("/tools/uploads/{upload_id}")
def delete_plugin_upload(upload_id: str) -> dict:
    try:
        directory = _directory(upload_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not (directory / "metadata.json").is_file():
        raise HTTPException(status_code=404, detail="Uploaded file not found")
    shutil.rmtree(directory)
    return {"ok": True}
