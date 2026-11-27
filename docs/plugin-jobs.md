# Asynchronous Plug-in Jobs (Stage 2)

External plugins support job-based execution without blocking the browser request. This is a generic capability and does not depend on the mutual-information framework. Existing synchronous `POST /tools/{tool_id}/run` remains available for backwards compatibility.

## Execution flow

1. The browser submits an existing plugin manifest configuration and compiled dataset with `POST /tools/{tool_id}/jobs`.
2. The API responds with **202 Accepted** and a `jobId`, usually with status `queued`.
3. A single local queue starts plugins in a separate Python process. The worker invokes the existing `run_tool(dataset, params)` function and validates the result with the existing tool runtime.
4. The browser polls `GET /tools/jobs/{jobId}` for `queued`, `running`, `completed`, `failed`, `cancelled`, or `interrupted` status.
5. After completion, the browser retrieves the result with `GET /tools/jobs/{jobId}/result`. The user must **Apply completed results** to insert returned molecular columns and descriptors into the *currently loaded* dataset. The browser checks that the dataset appears unchanged since submission.
6. Generic `addAnalysis` tables, when returned, are validated and **automatically persisted** to the Stage 1 `/analysis-results` store with `producer.kind = plugin`. They are not inserted into per-molecule columns.

There is no need to run the plugin twice when switching workspaces; the job persists and the Plug-in Tools page resumes polling it when reopened. The backend job data and results remain on disk after browser reload. A failed or cancelled run can be inspected in the job log.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/tools/{tool_id}/jobs` | Queue a plugin, return status (202) |
| `GET` | `/tools/jobs/{job_id}` | Poll current status, message, queue position and worker log tail |
| `GET` | `/tools/jobs/{job_id}/result` | Retrieve completed plugin output; 409 until completed |
| `DELETE` | `/tools/jobs/{job_id}` | Cancel queued/running plugin; returns status |

Example request body:

```json
{
  "dataset": {"ids": ["m1", "m2"], "columns": {}, "meta": {}},
  "params": {}
}
```

The response is a status object containing `jobId`, `status`, `toolId`, `toolName`, timestamps, and optional `analysisResultIds`. The complete output from the plugin is available through `/result` after successful completion.

## Plugin runner contract

Existing plugins need **no modification**:

```python
def run_tool(dataset, params):
    return {
        "message": "Completed",
        "addColumns": [
            {"name": "example_score", "kind": "numeric", "values": [0.0] * len(dataset["ids"])}
        ]
    }
```

A future plugin can also return a generic analysis table, using the schema from `docs/analysis-results.md`:

```python
def run_tool(dataset, params):
    return {
        "message": "Feature analysis finished",
        "addAnalysis": {
            "schemaVersion": 1,
            "title": "Feature scores",
            "tables": [{
                "id": "features",
                "title": "Per-feature scores",
                "columns": [
                    {"name": "feature", "type": "integer"},
                    {"name": "score", "type": "number"}
                ],
                "rows": [[0, 0.1], [1, 0.2]]
            }]
        }
    }
```

`addAnalysis` may be a single object or a list of up to eight analysis results. Each is validated using Stage 1 and saved automatically **when the plugin finishes through `/jobs`**. The backend fills in `producer.kind`, `producer.id`, `producer.jobId`, the dataset row count and a SHA-256 fingerprint of submitted row IDs; the original numerical tables are unchanged. A successful job status and result include `analysisResultIds`. The legacy synchronous `/run` endpoint validates this key but does **not** automatically persist these analysis tables; use `/jobs` for analysis-producing plugins.

## Configuration and operational notes

- By default, job files are stored under `plugin_jobs/` at the repository root. Override via `MOLCRAFT_PLUGIN_JOBS_DIR`.
- Input payloads are temporary JSON files in the job directory. They are removed after the job completes, fails, or is cancelled. Outputs, status, and log persist.
- The local queue accepts at most 32 queued jobs and runs **one plugin subprocess at a time**. This avoids several heavy numerical plugins competing for the same workstation. It also adds small overhead to short-running plugins.
- Cancellation terminates the plugin's child process (and its process group on POSIX). Side effects performed by plugins *outside* their output files cannot be automatically rolled back.
- Queued jobs are resumed after server restart; jobs marked running when the server restarts are marked **interrupted**. They must be resubmitted. Do not run multiple backend Uvicorn workers against the same job directory—job coordination is in-process, not distributed.
- Job inputs should not contain secrets. Job results and logs are stored on the local machine; take normal filesystem access precautions.
- The `MOLCRAFT_TOOLS_DIR` override is available for development/testing; the default is `backend/tools/`.
- The result-store `source.datasetFingerprint` currently hashes *row identifiers*, not descriptor values. Dataset provenance and arbitrary scientific-file artifacts can be enhanced in later stages.
- Stage 3 will make `/analysis-results` tables selectable and plottable in the existing Visualization workspace.

## Tests

From `webapp/database-explorer-lite/backend/`:

```bash
python -m unittest -v test_plugin_jobs.py test_analysis_results.py
```

To verify an actual plugin run via HTTP, start AutomaticMolCraft and use a compiled dataset in **Plug-in tools**. Run a lightweight existing tool (for example, Row index). Confirm the status transitions `queued → running → completed`, click **Apply completed results**, and check that the result column appears. Cancel another long-running test job only if an appropriate test tool is available. Avoid interrupting a real scientific calculation.
