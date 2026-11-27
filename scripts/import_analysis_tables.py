#!/usr/bin/env python3
"""Import a folder/ZIP of CSV tables as one generic schema-v1 analysis result.

This is a development/convenience script, NOT an MI implementation. It accepts
arbitrary tabular CSVs, infers basic column types, and sends them to the Stage 1
analysis-results API. The caller is responsible for accurate provenance.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path


def _column_type(values: list[str | None]) -> str:
    present = [v.strip() for v in values if v is not None and v.strip() != ""]
    if not present:
        return "string"
    if all(v.lower() in {"true", "false"} for v in present):
        return "boolean"
    if all(re.fullmatch(r"[+-]?\d+", v) for v in present):
        return "integer"
    try:
        if all(math.isfinite(float(v)) for v in present):
            return "number"
    except (ValueError, OverflowError):
        pass
    return "string"


def _convert(raw: str | None, kind: str, replace_label: tuple[str, str] | None):
    if raw is None or not raw.strip():
        return None
    v = raw.strip()
    if kind == "boolean":
        return v.lower() == "true"
    if kind == "integer":
        return int(v)
    if kind == "number":
        return float(v)
    return re.sub(r'(?<![a-zA-Z0-9])' + re.escape(replace_label[0]) + r'(?![a-zA-Z0-9])', replace_label[1], v) if replace_label else v


def _table_id(filename: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_-]", "_", Path(filename).stem)[:63]
    return name if name and name[0].isalpha() else f"table_{name}"[:64]


def _parse_csv(name: str, content: str, replace_label: tuple[str, str] | None) -> dict:
    reader = csv.DictReader(io.StringIO(content))
    names = reader.fieldnames
    if not names or len(set(names)) != len(names) or any(not n or n.isspace() for n in names):
        raise ValueError(f"Invalid or duplicate column names in {name}")
    records = list(reader)
    if any(None in row for row in records):
        raise ValueError(f"Inconsistent CSV field counts in {name}")
    types = [_column_type([row[col] for row in records]) for col in names]
    rows = [[_convert(row[col], types[i], replace_label) for i, col in enumerate(names)] for row in records]
    return {
        "id": _table_id(name),
        "title": Path(name).stem.replace("_", " ").title(),
        "columns": [{"name": name, "type": dtype} for name, dtype in zip(names, types)],
        "rows": rows,
    }


def make_payload(path: Path, *, title: str, dataset_id: str | None = None, row_count: int | None = None, replace_label: tuple[str, str] | None = None) -> dict:
    files: list[tuple[str, str]] = []
    if path.is_dir():
        for p in sorted(path.glob('*.csv')):
            files.append((p.name, p.read_text(encoding='utf-8-sig')))
    elif path.is_file() and path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                if name.lower().endswith('.csv') and not name.endswith('/'):
                    files.append((Path(name).name, archive.read(name).decode('utf-8-sig')))
    else:
        raise ValueError('Input must be a ZIP of CSVs or directory containing CSV files')
    if not files:
        raise ValueError('No CSV files found')
    tables = [_parse_csv(name, content, replace_label) for name, content in files]
    if len({t['id'] for t in tables}) != len(tables):
        raise ValueError('Input CSV names generate duplicate table IDs')
    source = {**({'datasetId': dataset_id} if dataset_id else {}), **({'rowCount': row_count} if row_count is not None else {})}
    return {
        'schemaVersion': 1,
        'title': title,
        'source': source or None,
        'producer': {'kind': 'import', 'id': 'csv-analysis-tables'},
        'metadata': {'description': 'Imported tabular results (not recalculated).', 'inputFiles': [name for name, _ in files], **({'labelCorrection': f'{replace_label[0]} → {replace_label[1]}'} if replace_label else {})},
        'parameters': {},
        'tables': tables,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, help='Directory or ZIP containing CSV analysis tables')
    parser.add_argument('--title', default='Imported analysis tables')
    parser.add_argument('--dataset-id', default=None, help='Source dataset label (not automatically verified)')
    parser.add_argument('--row-count', type=int, default=None, help='Original number of molecular records, if known')
    parser.add_argument('--replace-label', default=None, help='Exact string value substitution, e.g., CM=ID; never alters numeric values')
    parser.add_argument('--url', default='http://127.0.0.1:8000', help='AutomaticMolCraft backend URL')
    parser.add_argument('--dry-run', action='store_true', help='Validate CSV structure locally but do not upload')
    args = parser.parse_args()
    try:
        replacement = None
        if args.replace_label:
            if '=' not in args.replace_label:
                raise ValueError('--replace-label must be OLD=NEW')
            replacement = tuple(args.replace_label.split('=', 1))
        payload = make_payload(args.path, title=args.title, dataset_id=args.dataset_id, row_count=args.row_count, replace_label=replacement)
        print(f"Prepared {len(payload['tables'])} tables with {sum(len(t['rows']) for t in payload['tables'])} total rows")
        for table in payload['tables']:
            print(f"  {table['id']}: {len(table['rows'])} rows × {len(table['columns'])} columns")
        if args.dry_run:
            print('Dry run only; no data sent.')
            return 0
        data = json.dumps(payload, allow_nan=False).encode('utf-8')
        request = urllib.request.Request(args.url.rstrip('/') + '/analysis-results', data, {'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.load(response)
        print(f"Saved analysis: {result['id']}")
        print(f"View: {args.url.rstrip('/')}/analysis-results/{result['id']}")
        return 0
    except (ValueError, OSError, KeyError, urllib.error.HTTPError, zipfile.BadZipFile) as exc:
        if isinstance(exc, urllib.error.HTTPError):
            print(f'API HTTP error {exc.code}: {exc.read().decode(errors="replace")}', file=sys.stderr)
        else:
            print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
