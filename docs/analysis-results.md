# Generic analysis results — Stage 1 (backend)

This is groundwork for future asynchronous external plugins and general-purpose
visualization. **It does not run plugins or add plot types.** Existing plugin
endpoints (`GET /tools`, `POST /tools/{tool_id}/run`) and Analysis Tools remain
unchanged. **No MI calculations** are implemented in this stage.

## Result contract: `schemaVersion: 1`

A result is a **collection of numerical or categorical tables**, not a new
molecular-data column. Required fields: `title` (non-empty string) and `tables`
(non-empty array). `schemaVersion` defaults to `1` if omitted. A table has:

- `id`: a unique, short machine-readable identifier, e.g. `feature_scores`;
- `title`: a display title;
- `columns`: ordered objects `{ "name": "...", "type": "number | integer | string | boolean" }`, with optional `label` and `unit`;
- `rows`: arrays with exactly one cell per column, in order. `null` is permitted for missing cells. Numbers must be finite.

Optional top-level fields:

- `source`: caller-supplied dataset provenance: `datasetId`, `datasetFingerprint`, `rowCount`. These are **not verified** against a dataset registry in Stage 1. A later integration should populate a stable fingerprint from the actual dataset contents/version.
- `producer`: `{ "kind": "plugin | analysis_tool | import | manual", "id": "...", "jobId": "..." }` (`id`, `jobId` optional).
- `metadata` and `parameters`: JSON objects, for provenance and configuration.

A new immutable record receives a server-generated `id` and `createdAt` timestamp.
The list endpoint returns lightweight summaries instead of the possibly large
row arrays. Current limits: 64 tables, 256 columns per table, 100,000 rows total,
16 MiB per result. Larger binary arrays/artifacts will be added in a future stage;
please do not store massive arrays in this JSON format.

## Run and inspect

Start AutomaticMolCraft as usual from the repository root:

```bash
conda activate molcraft
# Only if installed already: no environment changes required for this stage.
automolcraft serve
```

Or run `./dev.sh`, or start the backend directly from
`webapp/database-explorer-lite/backend` using `uvicorn main:app --reload`.

Open `http://127.0.0.1:8000/docs` to view the API endpoints in Swagger.

In a **second terminal** at the repository root, run:

```bash
curl http://127.0.0.1:8000/healthz
curl http://127.0.0.1:8000/tools
curl http://127.0.0.1:8000/analysis-results
curl -X POST http://127.0.0.1:8000/analysis-results \
  -H 'Content-Type: application/json' \
  --data-binary @docs/examples/analysis_result_example.json
```

The final command returns HTTP 201 and an `id` of 32 hexadecimal characters.
Replace `<id>` below with that generated identifier (without angle brackets):

```bash
curl http://127.0.0.1:8000/analysis-results/<id>
curl 'http://127.0.0.1:8000/analysis-results?datasetFingerprint=example-not-a-real-hash'
curl -X DELETE http://127.0.0.1:8000/analysis-results/<id>
```

`GET /analysis-results` should return `{"total": 0, "items": []}` before
any results have been created. After the POST it should show one summary (or
one more than before), and GET by id returns the complete tables. The stored
result should remain available after restarting the server; DELETE removes it.

The example has deliberately made-up numeric values so it is **not** an MI result.

## Storage

By default, each result is stored as one JSON file in:

`<repository>/analysis_results/<result_id>.json`

The directory is created only when a result is saved. It is excluded by
`.gitignore`; there are no database migrations or frontend changes.

To store results elsewhere, set `MOLCRAFT_ANALYSIS_RESULTS_DIR` in your environment
or existing `.env` file (e.g., an absolute path on a local drive). Files are
written to a temporary file then atomically renamed. Treat the directory as
user-owned scientific data, and back it up if important. Do not expose this
unauthenticated local API to the public internet.

## Tests / regression checks

From `webapp/database-explorer-lite/backend`:

```bash
python -m unittest -v test_analysis_results.py
python -m py_compile main.py analysis_results.py tool_runtime.py
```

The tests cover saving, reloading, listing, filtering, pagination, deletion,
invalid numeric values/rows, path validation, API calls (if `httpx` is installed),
and compatibility with the original tool result validator and plugin discovery.

For broader manual checks in the existing app, see that Management can still
compile a dataset, Visualization still opens its existing views, Plug-in Tools
still lists existing plugins, and the original PCA or geometry plugin can run
on a small test dataset. No frontend code was changed by Stage 1.

### Planned later stages

- Stage 2: make external plugins asynchronous and register their outputs in the
  result store, sharing appropriate job-status machinery with Analysis Tools;
- Stage 3: add two *general-purpose* full-data plotting modes connected to
  the stored tables;
- Stage 4: implement the two actual MI plugins.

The stages can be rearranged to put visualization before async plugin execution,
but **Stage 1 intentionally does not wire a plugin runner to this endpoint**.
