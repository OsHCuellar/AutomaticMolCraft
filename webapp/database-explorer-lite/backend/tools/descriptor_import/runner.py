"""Attach a precomputed descriptor file to an existing molecular dataset."""
from __future__ import annotations

from tools.descriptor_import.reader import load_descriptor


def run_tool(dataset, params):
    filename_info = params.get("descriptor_file")
    if not isinstance(filename_info, dict) or not filename_info.get("path"):
        raise ValueError("Upload a descriptor file before running this tool")
    name = str(params.get("descriptor_name") or "").strip()
    if not name or name in dataset.get("columns", {}) or name in dataset.get("descriptors", {}):
        raise ValueError("Choose a new descriptor name that is not already used by a column or descriptor")
    matching = str(params.get("matching") or "id")
    if matching not in {"id", "row_order"}:
        raise ValueError("Unknown molecule-matching mode")
    if matching == "row_order" and params.get("confirm_row_order") is not True:
        raise ValueError("You must explicitly confirm that file rows match the loaded dataset's order")
    ids = list(map(str, dataset.get("ids", [])))
    vectors, dim, missing = load_descriptor(
        path=filename_info["path"], filename=filename_info["filename"],
        id_column=str(params.get("id_column") or "id"),
        matrix_key=str(params.get("matrix_key") or "values"),
        ids_key=str(params.get("ids_key") or "ids"),
        matching=matching, target_ids=ids,
        allow_partial=bool(params.get("allow_partial", False)),
    )
    result = {
        "message": f"Imported {name}: {len(vectors)} ID-aligned vectors, {dim} components each ({matching} matching).",
        "addDescriptor": {"name": name, "valuesById": vectors, "dtype": "float32",
                          "source": {"kind": "file", "label": filename_info["filename"]}},
        "stats": {"matchedMolecules": len(vectors), "missingMolecules": missing, "dimension": dim,
                  "matching": matching, "sourceFile": filename_info["filename"]},
    }
    if missing:
        result["warnings"] = [f"{missing} molecules have no vector in the imported file"]
    return result
