"""Parse CSV/NPY/NPZ descriptor matrices without pickle or implicit row pairing."""
from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

MAX_CELLS = 20_000_000
MAX_DIM = 20000


def _component_order(columns):
    parts = [re.fullmatch(r"(.*)_([0-9]+)", name) for name in columns]
    if all(parts) and len({part.group(1) for part in parts}) == 1:
        nums = [int(part.group(2)) for part in parts]
        if len(set(nums)) != len(nums):
            raise ValueError("Duplicate numeric feature suffixes")
        return sorted(columns, key=lambda name: int(name.rsplit("_", 1)[1]))
    return columns


def _load_csv(path: Path, id_column: str, matching: str):
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames or []
        if len(set(fieldnames)) != len(fieldnames) or not fieldnames:
            raise ValueError("CSV needs unique, nonempty column names")
        if matching == "id" and id_column not in fieldnames:
            raise ValueError(f"CSV is missing the ID column {id_column!r}")
        component_cols = [name for name in fieldnames if name != id_column]
        component_cols = _component_order(component_cols)
        if not component_cols:
            raise ValueError("CSV contains no descriptor feature columns")
        row_ids, values = [], []
        for line, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV row at line {line}")
            if matching == "id":
                row_ids.append(str(row[id_column]).strip())
            try:
                vector = [float(row[col]) for col in component_cols]
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Non-numeric descriptor component in CSV line {line}") from exc
            values.append(vector)
            if len(values) * len(component_cols) > MAX_CELLS:
                raise ValueError("Descriptor exceeds the 20-million-element safety limit")
    if not values:
        raise ValueError("CSV descriptor file is empty")
    return np.asarray(values, dtype=np.float64), row_ids if matching == "id" else None


def _load_numpy(path: Path, suffix: str, matrix_key: str, ids_key: str, matching: str):
    # np.load is intentionally never used with allow_pickle=True.
    if suffix == ".npy":
        if matching == "id":
            raise ValueError("NPY matrices do not contain molecule IDs. Select row-order matching with explicit confirmation, or use NPZ with an ids array.")
        matrix = np.load(path, allow_pickle=False, mmap_mode="r")
        return matrix, None
    # Reject highly compressed archives that would consume excessive memory.
    try:
        with ZipFile(path) as zipped:
            members = zipped.infolist()
            if len(members) > 32 or sum(item.file_size for item in members) > 256 * 1024 * 1024:
                raise ValueError("NPZ archive exceeds the 256 MiB / 32-entry limit")
    except BadZipFile as exc:
        raise ValueError("Invalid NPZ archive") from exc
    with np.load(path, allow_pickle=False) as archive:
        if matrix_key not in archive:
            raise ValueError(f"NPZ is missing matrix key {matrix_key!r}; available: {archive.files}")
        matrix = archive[matrix_key]
        row_ids = None
        if matching == "id":
            if ids_key not in archive:
                raise ValueError(f"NPZ is missing molecule-ID key {ids_key!r}")
            id_array = archive[ids_key]
            if id_array.ndim != 1 or id_array.dtype.kind not in {"U", "S"}:
                raise ValueError("NPZ IDs must be a one-dimensional string array (no pickle)")
            row_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in id_array.tolist()]
        return matrix, row_ids


def load_descriptor(path: str, filename: str, id_column: str, matrix_key: str,
                    ids_key: str, matching: str, target_ids: list[str], allow_partial: bool):
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        matrix, row_ids = _load_csv(Path(path), id_column, matching)
    elif suffix in {".npy", ".npz"}:
        matrix, row_ids = _load_numpy(Path(path), suffix, matrix_key, ids_key, matching)
    else:
        raise ValueError("Supported descriptor file formats are .csv, .npy and .npz")
    if not isinstance(matrix, np.ndarray) or matrix.ndim != 2:
        raise ValueError("Descriptor matrix must have shape (n_molecules, n_features)")
    n, dim = matrix.shape
    if n < 1 or dim < 1 or dim > MAX_DIM or n * dim > MAX_CELLS:
        raise ValueError("Descriptor matrix dimensions exceed the supported range")
    if matrix.dtype.kind not in {"f", "i", "u"}:
        raise ValueError("Descriptor matrix must contain real numeric values")
    if len(target_ids) != len(set(target_ids)) or not target_ids:
        raise ValueError("Loaded dataset must contain unique molecule IDs")
    if not np.isfinite(matrix).all():
        raise ValueError("Descriptor matrix contains NaN or infinity")
    # Conversion is deliberate: AutomaticMolCraft descriptor records currently store float32.
    with np.errstate(over="ignore", invalid="ignore"):
        matrix = np.asarray(matrix, dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Descriptor matrix contains values outside the float32 range")
    if matching == "row_order":
        if n != len(target_ids):
            raise ValueError(f"Row-order matching requires {len(target_ids)} rows, found {n}")
        row_ids = target_ids
    if row_ids is None or len(row_ids) != n or not all(row_ids):
        raise ValueError("Missing or invalid descriptor molecule IDs")
    if len(set(row_ids)) != len(row_ids):
        raise ValueError("Descriptor file has duplicate molecule IDs")
    input_set, dataset_set = set(row_ids), set(target_ids)
    extras = input_set - dataset_set
    missing = dataset_set - input_set
    if extras:
        raise ValueError(f"Descriptor contains {len(extras)} unknown molecule IDs (e.g. {sorted(extras)[0]!r})")
    if missing and not allow_partial:
        raise ValueError(f"Descriptor is missing {len(missing)} dataset molecules; enable partial import explicitly if appropriate")
    values_by_id = {row_id: row.tolist() for row_id, row in zip(row_ids, matrix)}
    return values_by_id, dim, len(missing)
