"""Convert existing numeric properties into an ID-aligned vector descriptor."""
from __future__ import annotations

import math
import re
import struct


def run_tool(dataset, params):
    name = str(params.get("descriptor_name", "")).strip()
    cols = list(params.get("columns") or [])
    if not name or not cols or len(set(cols)) != len(cols):
        raise ValueError("Specify a descriptor name and distinct component columns")
    if name in dataset.get("columns", {}) or name in dataset.get("descriptors", {}):
        raise ValueError(f"The name {name!r} is already in use")
    numeric = set((dataset.get("meta") or {}).get("numericColumns") or [])
    if not set(cols).issubset(numeric):
        raise ValueError("Selected components must all be numeric")
    parts = [re.fullmatch(r"(.*)_([0-9]+)", col) for col in cols]
    if all(parts) and len({part.group(1) for part in parts}) == 1:
        suffixes = [int(part.group(2)) for part in parts]
        if len(set(suffixes)) != len(suffixes):
            raise ValueError("Ambiguous component suffixes")
        cols.sort(key=lambda col: int(col.rsplit("_", 1)[1]))

    ids = list(map(str, dataset.get("ids", [])))
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError("Dataset needs unique, nonempty molecule IDs")
    values = dataset.get("columns") or {}
    if any(col not in values or len(values[col]) != len(ids) for col in cols):
        raise ValueError("Component lengths do not match dataset IDs")
    vectors = {}
    for i, mol_id in enumerate(ids):
        vector = []
        for col in cols:
            value = values[col][i]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Invalid numeric value in {col!r} for molecule {mol_id!r}")
            try:
                value32 = struct.unpack("<f", struct.pack("<f", float(value)))[0]
            except OverflowError as exc:
                raise ValueError(f"Value in {col!r} exceeds float32 range") from exc
            if not math.isfinite(value32):
                raise ValueError(f"Value in {col!r} exceeds float32 range")
            vector.append(value32)
        vectors[mol_id] = vector
    keep = bool(params.get("keep_columns", True))
    result = {
        "message": f"Created {name} ({len(cols)} features, {len(ids)} molecules). Component order: {', '.join(cols)}.",
        "addDescriptor": {"name": name, "valuesById": vectors, "dtype": "float32",
                          "source": {"kind": "tool", "label": "Columns → Descriptor"}},
        "stats": {"molecules": len(ids), "dimension": len(cols), "sourceColumns": ", ".join(cols)},
    }
    if not keep:
        result["removeColumns"] = cols
        result["message"] += " Source columns will be removed when the completed job is applied."
    return result
