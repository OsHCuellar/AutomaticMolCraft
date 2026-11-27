"""Stage 2 tests: python -m unittest -v test_plugin_jobs.py test_analysis_results.py"""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from plugin_jobs import PluginJobManager, router


class TestPluginJobs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        tools = self.root / "tools"
        for tool_id, delay, fail, analytical in (
            ("quick", 0, False, False),
            ("slow", 1.2, False, False),
            ("error", 0, True, False),
            ("analysis", 0, False, True),
        ):
            folder = tools / tool_id
            folder.mkdir(parents=True)
            (folder / "manifest.json").write_text(json.dumps({
                "id": tool_id, "name": tool_id, "inputs": [],
                "output": {"kind": "add_columns"},
            }), encoding="utf-8")
            (folder / "runner.py").write_text(f'''
import time
def run_tool(dataset, params):
    time.sleep({delay!r})
    if {fail!r}:
        raise RuntimeError("intentional test failure")
    if {analytical!r}:
        return {{"message": "Analysis produced", "addAnalysis": {{
            "title": "Example numeric table", "schemaVersion": 1,
            "tables": [{{"id": "values", "title": "Values", "columns": [
                {{"name": "index", "type": "integer"}},
                {{"name": "score", "type": "number"}}],
                "rows": [[0, 0.5], [1, 0.7]]}}]
        }}}}
    return {{"message": "Done", "addColumns": [{{
        "name": "row_score", "kind": "numeric", "values": [float(i) for i in range(len(dataset["ids"]))]
    }}]}}
''', encoding="utf-8")
        env = patch.dict(os.environ, {
            "MOLCRAFT_TOOLS_DIR": str(tools),
            "MOLCRAFT_PLUGIN_JOBS_DIR": str(self.root / "jobs"),
            "MOLCRAFT_ANALYSIS_RESULTS_DIR": str(self.root / "results"),
        })
        env.start()
        self.addCleanup(env.stop)
        self.client = TestClient(FastAPI())
        self.client.app.include_router(router)

    def submit(self, name):
        response = self.client.post(f"/tools/{name}/jobs", json={
            "dataset": {"ids": ["mol_1", "mol_2"], "columns": {}, "meta": {}}, "params": {},
        })
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()["jobId"]

    def wait(self, job_id, timeout=8):
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            response = self.client.get(f"/tools/jobs/{job_id}")
            self.assertEqual(response.status_code, 200, response.text)
            state = response.json()
            if state["status"] in {"completed", "failed", "cancelled", "interrupted"}:
                return state
            time.sleep(0.05)
        self.fail(f"Timed out waiting for plugin job {job_id}")

    def test_job_creation_completion_result_and_restart(self):
        job_id = self.submit("quick")
        self.assertEqual(self.client.get(f"/tools/jobs/{job_id}/result").status_code, 409)
        state = self.wait(job_id)
        self.assertEqual(state["status"], "completed", state)
        self.assertTrue(state["hasResult"])
        result = self.client.get(f"/tools/jobs/{job_id}/result")
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["addColumns"][0]["values"], [0.0, 1.0])
        reloaded = PluginJobManager(self.root / "jobs")
        self.assertEqual(reloaded.get(job_id)["status"], "completed")

    def test_failed_job_has_log_and_does_not_block_queue(self):
        jid = self.submit("error")
        state = self.wait(jid)
        self.assertEqual(state["status"], "failed", state)
        self.assertIn("intentional test failure", state.get("logTail", ""))
        self.assertEqual(self.wait(self.submit("quick"))["status"], "completed")

    def test_cancel_running_job_and_queued_job(self):
        first = self.submit("slow")
        second = self.submit("quick")
        queued = self.client.delete(f"/tools/jobs/{second}")
        self.assertEqual(queued.json()["status"], "cancelled")
        running = self.client.delete(f"/tools/jobs/{first}")
        self.assertEqual(running.json()["status"], "cancelled")
        self.assertEqual(self.wait(first)["status"], "cancelled")
        self.assertEqual(self.wait(second)["status"], "cancelled")

    def test_plugin_analysis_output_is_saved_in_stage1_store(self):
        from analysis_results import get_analysis_result_store
        jid = self.submit("analysis")
        state = self.wait(jid)
        self.assertEqual(state["status"], "completed", state)
        self.assertEqual(len(state["analysisResultIds"]), 1)
        record = get_analysis_result_store().get(state["analysisResultIds"][0])
        self.assertEqual(record["producer"]["kind"], "plugin")
        self.assertEqual(record["producer"]["jobId"], jid)
        self.assertEqual(record["source"]["rowCount"], 2)
        self.assertEqual(record["tables"][0]["rows"], [[0, 0.5], [1, 0.7]])
        self.assertEqual(self.client.get(f"/tools/jobs/{jid}/result").json()["analysisResultIds"], state["analysisResultIds"])

    def test_bad_id_and_unknown_tool(self):
        self.assertEqual(self.client.get("/tools/jobs/../../etc/passwd").status_code, 404)
        self.assertEqual(self.client.get("/tools/jobs/INVALID").status_code, 400)
        self.assertEqual(self.client.post("/tools/missing/jobs", json={"dataset": {}, "params": {}}).status_code, 404)

    def test_recovery_marks_running_job_interrupted(self):
        folder = self.root / "jobs" / ("a" * 32)
        folder.mkdir(parents=True)
        (folder / "status.json").write_text(json.dumps({"jobId": "a" * 32, "status": "running"}), encoding="utf-8")
        manager = PluginJobManager(self.root / "jobs")
        self.assertEqual(manager.get("a" * 32)["status"], "interrupted")


if __name__ == "__main__":
    unittest.main()
