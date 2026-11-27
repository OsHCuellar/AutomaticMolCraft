"""Persistent, dataset-level tabular analysis results (schema v1).

Independent of any particular scientific plugin.  Stage 1 provides a validated
REST resource; subsequent stages connect asynchronous plugin jobs and plotting.
Files are written atomically so a failed write does not expose a partial result.
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query

router = APIRouter(tags=["Analysis results"])

# Limits prevent accidental multi-GB JSON responses. Larger numerical arrays and
# binary artifacts can be supported through a separate file-based format later.
MAX_TABLES = 64
MAX_COLUMNS = 256
MAX_TOTAL_ROWS = 100_000
MAX_RESULT_BYTES = 16 * 1024 * 1024
MAX_METADATA_BYTES = 64 * 1024
VALID_RESULT_ID = re.compile(r"^[a-f0-9]{32}$")
VALID_TABLE_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
COLUMN_TYPES = {"number", "integer", "string", "boolean"}


class AnalysisResultError(ValueError):
    """The supplied analysis result does not conform to the public contract."""


def _text(value: Any, path: str, *, max_length: int = 256) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > max_length:
        raise AnalysisResultError(f"{path} must be a non-empty string (max {max_length} chars)")
    return value.strip()


def _json_size(value: Any, path: str, max_bytes: int) -> None:
    try:
        size = len(json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf-8"))
    except (ValueError, TypeError, OverflowError) as exc:
        raise AnalysisResultError(f"{path} must contain only finite JSON values") from exc
    if size > max_bytes:
        raise AnalysisResultError(f"{path} exceeds {max_bytes} bytes")


def _check_keys(obj: Any, path: str, allowed: set[str]) -> dict[str, Any]:
    if not isinstance(obj, dict) or not all(isinstance(k, str) for k in obj):
        raise AnalysisResultError(f"{path} must be a JSON object with string keys")
    extra = set(obj) - allowed
    if extra:
        raise AnalysisResultError(f"{path} has unsupported fields: {sorted(extra)}")
    return obj


def _optional_metadata(value: Any, path: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise AnalysisResultError(f"{path} must be a JSON object")
    _json_size(value, path, MAX_METADATA_BYTES)
    return value


def _validate_source(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    src = _check_keys(value, "source", {"datasetId", "datasetFingerprint", "rowCount"})
    output: dict[str, Any] = {}
    for key in ("datasetId", "datasetFingerprint"):
        if key in src:
            output[key] = _text(src[key], f"source.{key}", max_length=512)
    if "rowCount" in src:
        n = src["rowCount"]
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise AnalysisResultError("source.rowCount must be a non-negative integer")
        output["rowCount"] = n
    if not output:
        raise AnalysisResultError("source must contain at least one identifying field")
    # Provenance is supplied by the caller at this stage; it is not yet checked
    # against a backend-managed molecular dataset registry.
    return output


def _validate_producer(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    producer = _check_keys(value, "producer", {"kind", "id", "jobId"})
    kind = producer.get("kind")
    if not isinstance(kind, str) or kind not in {"plugin", "analysis_tool", "import", "manual"}:
        raise AnalysisResultError("producer.kind must be plugin, analysis_tool, import, or manual")
    output = {"kind": kind}
    for key in ("id", "jobId"):
        if key in producer:
            output[key] = _text(producer[key], f"producer.{key}", max_length=256)
    return output


def _validate_cell(value: Any, dtype: str, path: str) -> Any:
    if value is None:
        return None
    if dtype == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(value, float) and not math.isfinite(value)):
            raise AnalysisResultError(f"{path} must be a finite number or null")
    elif dtype == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise AnalysisResultError(f"{path} must be an integer or null")
    elif dtype == "string":
        if not isinstance(value, str):
            raise AnalysisResultError(f"{path} must be a string or null")
    elif dtype == "boolean":
        if not isinstance(value, bool):
            raise AnalysisResultError(f"{path} must be a boolean or null")
    return value


def validate_analysis_result(payload: Any) -> dict[str, Any]:
    """Normalize one schema-v1 table collection; reject invalid/misleading data."""
    data = _check_keys(
        payload,
        "result",
        {"schemaVersion", "title", "source", "producer", "metadata", "parameters", "tables"},
    )
    if type(data.get("schemaVersion", 1)) is not int or data.get("schemaVersion", 1) != 1:
        raise AnalysisResultError("Only schemaVersion 1 is supported")
    title = _text(data.get("title"), "title")
    source = _validate_source(data.get("source"))
    producer = _validate_producer(data.get("producer"))
    metadata = _optional_metadata(data.get("metadata"), "metadata")
    parameters = _optional_metadata(data.get("parameters"), "parameters")
    tables = data.get("tables")
    if not isinstance(tables, list) or not (1 <= len(tables) <= MAX_TABLES):
        raise AnalysisResultError(f"tables must be a list with 1–{MAX_TABLES} items")

    normalized_tables: list[dict[str, Any]] = []
    seen_table_ids: set[str] = set()
    total_rows = 0
    for i, raw_table in enumerate(tables):
        table = _check_keys(raw_table, f"tables[{i}]", {"id", "title", "columns", "rows"})
        table_id = _text(table.get("id"), f"tables[{i}].id", max_length=64)
        if not VALID_TABLE_ID.fullmatch(table_id):
            raise AnalysisResultError(f"tables[{i}].id must start with a letter and use letters, digits, '-' or '_'")
        if table_id in seen_table_ids:
            raise AnalysisResultError(f"Duplicate table id: {table_id}")
        seen_table_ids.add(table_id)
        table_title = _text(table.get("title"), f"tables[{i}].title")
        columns = table.get("columns")
        if not isinstance(columns, list) or not (1 <= len(columns) <= MAX_COLUMNS):
            raise AnalysisResultError(f"tables[{i}].columns must have 1–{MAX_COLUMNS} items")
        normalized_columns: list[dict[str, str]] = []
        seen_columns: set[str] = set()
        for j, raw_col in enumerate(columns):
            col = _check_keys(raw_col, f"tables[{i}].columns[{j}]", {"name", "type", "label", "unit"})
            name = _text(col.get("name"), f"tables[{i}].columns[{j}].name")
            if name in seen_columns:
                raise AnalysisResultError(f"Duplicate column name '{name}' in table '{table_id}'")
            seen_columns.add(name)
            dtype = col.get("type")
            if not isinstance(dtype, str) or dtype not in COLUMN_TYPES:
                raise AnalysisResultError(f"tables[{i}].columns[{j}].type must be one of {sorted(COLUMN_TYPES)}")
            output_col = {"name": name, "type": dtype}
            for optional in ("label", "unit"):
                if optional in col:
                    output_col[optional] = _text(col[optional], f"tables[{i}].columns[{j}].{optional}")
            normalized_columns.append(output_col)

        rows = table.get("rows")
        if not isinstance(rows, list):
            raise AnalysisResultError(f"tables[{i}].rows must be a list")
        total_rows += len(rows)
        if total_rows > MAX_TOTAL_ROWS:
            raise AnalysisResultError(f"Result exceeds {MAX_TOTAL_ROWS} rows across all tables")
        for j, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != len(normalized_columns):
                raise AnalysisResultError(f"tables[{i}].rows[{j}] must have {len(normalized_columns)} cells")
            for k, (cell, col) in enumerate(zip(row, normalized_columns)):
                _validate_cell(cell, col["type"], f"tables[{i}].rows[{j}][{k}]")
        normalized_tables.append({"id": table_id, "title": table_title, "columns": normalized_columns, "rows": rows})

    normalized = {
        "schemaVersion": 1,
        "title": title,
        "source": source,
        "producer": producer,
        "metadata": metadata,
        "parameters": parameters,
        "tables": normalized_tables,
    }
    _json_size(normalized, "result", MAX_RESULT_BYTES)
    return normalized


def _summary(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": record["id"],
        "schemaVersion": record["schemaVersion"],
        "title": record["title"],
        "createdAt": record["createdAt"],
        "source": record["source"],
        "producer": record["producer"],
        "tableSummaries": [
            {"id": t["id"], "title": t["title"], "rowCount": len(t["rows"]), "columnCount": len(t["columns"])}
            for t in record["tables"]
        ],
    }


class AnalysisResultStore:
    """Small local JSON store. Read/list/create work across process restarts."""

    def __init__(self, directory: Path):
        self.directory = Path(directory).expanduser().resolve()

    def _path(self, result_id: str) -> Path:
        if not isinstance(result_id, str) or not VALID_RESULT_ID.fullmatch(result_id):
            raise FileNotFoundError(result_id)
        return self.directory / f"{result_id}.json"

    def create(self, payload: Any) -> dict[str, Any]:
        validated = validate_analysis_result(payload)
        record = {
            "id": uuid.uuid4().hex,
            "createdAt": datetime.now(timezone.utc).isoformat(),
            **validated,
        }
        self.directory.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) > MAX_RESULT_BYTES:
            raise AnalysisResultError(f"Stored result exceeds {MAX_RESULT_BYTES} bytes")
        tmp_path: Path | None = None
        try:
            fd, tmp_name = tempfile.mkstemp(prefix=".result-", suffix=".tmp", dir=self.directory)
            tmp_path = Path(tmp_name)
            with os.fdopen(fd, "wb") as f:
                f.write(encoded)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self._path(record["id"]))
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
        return _summary(record)

    def get(self, result_id: str) -> dict[str, Any]:
        path = self._path(result_id)
        try:
            with path.open("r", encoding="utf-8") as f:
                record = json.load(f)
        except FileNotFoundError:
            raise
        except (json.JSONDecodeError, UnicodeError) as exc:
            raise OSError(f"Corrupt analysis result {result_id}") from exc
        if not isinstance(record, dict) or record.get("id") != result_id:
            raise OSError(f"Invalid stored analysis result {result_id}")
        return record

    def list(self, *, limit: int = 100, offset: int = 0, dataset_fingerprint: str | None = None) -> dict[str, Any]:
        summaries: list[dict[str, Any]] = []
        if self.directory.is_dir():
            for path in self.directory.glob("*.json"):
                if not VALID_RESULT_ID.fullmatch(path.stem):
                    continue
                record = self.get(path.stem)
                if dataset_fingerprint is not None and (record.get("source") or {}).get("datasetFingerprint") != dataset_fingerprint:
                    continue
                summaries.append(_summary(record))
        summaries.sort(key=lambda r: (r["createdAt"], r["id"]), reverse=True)
        return {"total": len(summaries), "items": summaries[offset : offset + limit]}

    def delete(self, result_id: str) -> bool:
        path = self._path(result_id)
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False


def get_analysis_result_store() -> AnalysisResultStore:
    # Evaluate at request time: main.py loads .env after importing modules.
    repo_root = Path(__file__).resolve().parents[3]
    default = repo_root / "analysis_results"
    return AnalysisResultStore(Path(os.environ.get("MOLCRAFT_ANALYSIS_RESULTS_DIR", str(default))))


@router.post("/analysis-results", status_code=201)
def create_analysis_result(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        return get_analysis_result_store().create(payload)
    except AnalysisResultError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/analysis-results")
def list_analysis_results(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    dataset_fingerprint: str | None = Query(None, alias="datasetFingerprint"),
) -> dict[str, Any]:
    return get_analysis_result_store().list(limit=limit, offset=offset, dataset_fingerprint=dataset_fingerprint)


@router.get("/analysis-results/{result_id}")
def get_analysis_result(result_id: str) -> dict[str, Any]:
    try:
        return get_analysis_result_store().get(result_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Analysis result not found") from exc


@router.delete( "/analysis-results/{result_id}", status_code=204, response_model=None,)
def delete_analysis_result(result_id: str) -> None:
    try:
        found = get_analysis_result_store().delete(result_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Analysis result not found") from exc
    if not found:
        raise HTTPException(status_code=404, detail="Analysis result not found")
