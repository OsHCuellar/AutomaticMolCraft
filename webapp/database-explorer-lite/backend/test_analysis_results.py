"""Stage 1 checks: python -m unittest -v test_analysis_results.py"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analysis_results import AnalysisResultError, AnalysisResultStore, validate_analysis_result, router
from tool_runtime import discover_tools, validate_tool_result

try:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import httpx  # noqa: F401
    HAS_TEST_CLIENT = True
except ImportError:
    HAS_TEST_CLIENT = False


def example_payload():
    return {
        "schemaVersion": 1,
        "title": "Generic feature statistics",
        "source": {"datasetId": "ethanol", "datasetFingerprint": "sha256:example", "rowCount": 7976},
        "producer": {"kind": "manual", "id": "test-seed"},
        "metadata": {"unit": "nats"},
        "parameters": {"example": True},
        "tables": [
            {
                "id": "features",
                "title": "Per-feature values",
                "columns": [
                    {"name": "feature", "type": "integer", "label": "Feature"},
                    {"name": "score", "type": "number"},
                    {"name": "flagged", "type": "boolean"},
                    {"name": "label", "type": "string"},
                ],
                "rows": [[0, 0.3, False, "orbital_0"], [1, None, True, "orbital_1"]],
            }
        ],
    }


class TestAnalysisResultStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = AnalysisResultStore(Path(self.tmp.name) / "results")

    def test_create_read_list_filter_paginate_delete_and_restart(self):
        saved = self.store.create(example_payload())
        rid = saved["id"]
        self.assertEqual(len(rid), 32)
        self.assertEqual(saved["tableSummaries"][0]["rowCount"], 2)
        reloaded = AnalysisResultStore(self.store.directory)
        record = reloaded.get(rid)
        self.assertEqual(record["tables"][0]["rows"][0], [0, 0.3, False, "orbital_0"])
        self.assertEqual(reloaded.list()["total"], 1)
        self.assertEqual(reloaded.list(dataset_fingerprint="other")["total"], 0)
        self.assertEqual(reloaded.list(dataset_fingerprint="sha256:example")["total"], 1)
        self.assertEqual(reloaded.list(offset=1)["items"], [])
        self.assertTrue(reloaded.delete(rid))
        self.assertFalse(reloaded.delete(rid))
        self.assertEqual(reloaded.list()["total"], 0)
        with self.assertRaises(FileNotFoundError):
            reloaded.get(rid)

    def test_schema_rejections(self):
        scenarios = [
            ("nonfinite", lambda x: x["tables"][0]["rows"][0].__setitem__(1, float("nan"))),
            ("boolean-as-number", lambda x: x["tables"][0]["rows"][0].__setitem__(1, True)),
            ("bad-width", lambda x: x["tables"][0]["rows"].append([1, 0.2])),
            ("duplicate-column", lambda x: x["tables"][0]["columns"][1].__setitem__("name", "feature")),
            ("unsupported-cell-type", lambda x: x["tables"][0]["columns"][1].__setitem__("type", {})),
            ("invalid-source", lambda x: x["source"].__setitem__("rowCount", -1)),
            ("bad-producer", lambda x: x["producer"].__setitem__("kind", [])),
            ("unknown-field", lambda x: x.__setitem__("future", 1)),
            ("bad-table-id", lambda x: x["tables"][0].__setitem__("id", "../outside")),
        ]
        for name, modify in scenarios:
            with self.subTest(name=name):
                data = example_payload()
                modify(data)
                with self.assertRaises(AnalysisResultError):
                    validate_analysis_result(data)

    def test_no_path_traversal(self):
        for id_ in ("../secrets", ".", "a" * 32 + "/../b", "invalid"):
            with self.assertRaises(FileNotFoundError):
                self.store.get(id_)

    def test_legacy_plugin_result_still_valid(self):
        dataset = {"ids": ["one", "two"], "columns": {}}
        legacy = {"addColumns": [{"name": "score", "kind": "numeric", "values": [1.0, None]}]}
        normalized = validate_tool_result(legacy, dataset)
        self.assertEqual(normalized["addColumns"][0]["name"], "score")
        tools, errors = discover_tools()
        self.assertTrue(tools, f"Expected existing tools to remain discoverable: {errors}")


@unittest.skipUnless(HAS_TEST_CLIENT, "Install httpx to run FastAPI API smoke tests")
class TestAnalysisResultsAPI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = patch.dict(os.environ, {"MOLCRAFT_ANALYSIS_RESULTS_DIR": self.tmp.name})
        self.env.start()
        self.addCleanup(self.env.stop)
        app = FastAPI()
        app.include_router(router)
        self.client = TestClient(app)

    def test_post_list_get_delete_and_validation(self):
        created = self.client.post("/analysis-results", json=example_payload())
        self.assertEqual(created.status_code, 201, created.text)
        result_id = created.json()["id"]
        self.assertEqual(self.client.get("/analysis-results").json()["total"], 1)
        self.assertEqual(
            self.client.get("/analysis-results", params={"datasetFingerprint": "sha256:example"}).json()["total"], 1
        )
        self.assertEqual(self.client.get(f"/analysis-results/{result_id}").json()["tables"][0]["rows"][0][1], 0.3)
        invalid = example_payload()
        invalid["tables"][0]["rows"][0][1] = "not a number"
        self.assertEqual(self.client.post("/analysis-results", json=invalid).status_code, 422)
        self.assertEqual(self.client.get("/analysis-results/../../etc/passwd").status_code, 404)
        self.assertEqual(self.client.delete(f"/analysis-results/{result_id}").status_code, 204)
        self.assertEqual(self.client.get(f"/analysis-results/{result_id}").status_code, 404)


if __name__ == "__main__":
    unittest.main()
