# Backend

Run locally:

```bash
cd webapp/database-explorer-lite/backend
pip install -r requirements.txt
uvicorn main:app --reload
```

## Environment loading

On startup, backend auto-loads the first `.env` file found in this order:

1. `webapp/database-explorer-lite/.env`
2. `webapp/database-explorer-lite/backend/.env` (fallback)

Only variables not already set in the process environment are loaded from file.

## Generation directories

Generation roots are configurable via:

- `MOLCRAFT_MODELS_DIR` (default: `<repo>/models`)
- `MOLCRAFT_OUTPUTS_DIR` (default: `<repo>/outputs`)

Each generation job writes to:

`<outputs_root>/<model_id>/<YYYY-MM-DD>/<HHMMSS>_<job_id>/`

Files include:

- `config.yaml`
- `job.log`
- `status.json`
- `output/*.xyz`

## Analysis-level results (Stage 1)

The backend now provides a generic, persistent table-result API at `/analysis-results`.
See [docs/analysis-results.md](../../../docs/analysis-results.md) for the schema,
example `curl` requests, limits, storage location, and tests. Existing plugin
execution remains unchanged; the new API does not yet run computations.


### External plug-in background jobs (Stage 2)

The Plug-in Tools frontend now submits jobs to `POST /tools/{tool_id}/jobs`, polls `GET /tools/jobs/{job_id}`, and retrieves the result from `GET /tools/jobs/{job_id}/result`. Plugin work executes in a cancellable subprocess. The old synchronous `/tools/{tool_id}/run` remains available. Generic `addAnalysis` result tables are validated and persisted via Stage 1. See `docs/plugin-jobs.md` in the repository root.
